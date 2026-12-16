"""Run the wfc schedule or a single-GPU sequential baseline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
from queue import Empty
import random
import signal
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
from PIL import Image
import torch
import torch.multiprocessing as mp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def worker_frames(rank, workers, frames):
    return range(rank + 1, frames, workers)


def output_name(config):
    prefix = (f"seq_N{config.N}_w1" if config.sequential
              else f"ho_N{config.N}L{config.L}_w{config.workers}")
    if config.compile:
        prefix += "_c"
    return f"{prefix}_{config.frames}{config.tag}"


def map_tensors(value, transform):
    if isinstance(value, torch.Tensor):
        return transform(value)
    if isinstance(value, dict):
        return {key: map_tensors(item, transform) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map_tensors(item, transform) for item in value)
    return value


def decode_train_views(data, seq, frame, metadata):
    """Decode the train images and masks without touching CUDA or RNG."""
    seq_dir = Path(data) / seq
    views = []
    for filename in metadata["fn"][frame]:
        with Image.open(seq_dir / "ims" / filename) as image:
            rgb = np.array(image, dtype=np.uint8)
        with Image.open(seq_dir / "seg" / filename.replace(".jpg", ".png")) as image:
            seg = np.array(image, dtype=np.uint8)
        views.append((torch.from_numpy(rgb), torch.from_numpy(seg)))
    return views


def upload_train_views(g0, frame, decoded, device):
    md = g0.META["train"]
    views = []
    for c, (im, seg) in enumerate(decoded):
        cam = g0.setup_camera(md["w"], md["h"], md["k"][frame][c],
                              md["w2c"][frame][c], near=1.0, far=100)
        im = im.to(device).float().permute(2, 0, 1) / 255
        seg = seg.to(device).float()
        views.append({"cam": cam, "im": im, "id": c,
                      "seg": torch.stack((seg, torch.zeros_like(seg), 1 - seg))})
    return views


class DynamicTrainer:
    def __init__(self, config, rank, frame0_path):
        from experiments.g0 import g0

        self.g0 = g0
        self.seq = config.seq
        self.device = torch.device("cuda", config.devices[rank])
        torch.cuda.set_device(self.device)
        self.gpu_name = torch.cuda.get_device_name(self.device)
        g0.META = {}
        for split in ("train", "test"):
            with (Path(g0.DATA) / self.seq / f"{split}_meta.json").open() as stream:
                g0.META[split] = json.load(stream)

        self.f0 = torch.load(frame0_path, map_location="cpu", weights_only=False)
        self.f0["snap"]["params"] = self.to_device(self.f0["snap"]["params"])
        self.f0["vars"] = self.to_device(self.f0["vars"])
        self.gaussians = self.f0["snap"]["params"]["means3D"].shape[0]
        self.cc = g0.fit_cc(self.f0, self.seq) if config.eval == "inline" else None
        self.regularizer = None
        if config.compile:
            from experiments.mgpu.losses import COMPILE_MODE, gaussian_indices, image_loss, regularizer

            self.indices = gaussian_indices(self.f0["snap"]["params"])
            self.image_loss = image_loss
            self.regularizer = torch.compile(regularizer, mode=COMPILE_MODE)

    def to_device(self, value):
        return map_tensors(value, lambda tensor: tensor.to(self.device))

    def frame0_result(self):
        if self.cc is None:
            return {"frame": 0}
        return dict(self.evaluate(self.f0["snap"]["params"],
                                  self.g0.load_views(self.seq, 0, "train"), 0), frame=0)

    def decode(self, frame):
        return decode_train_views(self.g0.DATA, self.seq, frame, self.g0.META["train"])

    def upload_views(self, frame, decoded):
        return upload_train_views(self.g0, frame, decoded, self.device)

    def first_packet(self):
        init = self.f0["snap"]
        return {"init": init, "prev": self.g0.light_of(init)}

    def upload_packet(self, packet):
        init = dict(packet["init"], params=self.to_device(packet["init"]["params"]))
        # Optimizer.load_state_dict, called by start_frame, transfers Adam's
        # moments to the parameter devices and keeps non-capturable steps on CPU.
        return {"init": init, "prev": self.to_device(packet["prev"])}

    def start(self, packet, *, frame0=None):
        ref = self.g0.light_of(packet["init"])
        if frame0 is None:
            frame0 = self.f0
        params, variables, optimizer = self.g0.start_frame(frame0, packet["init"], ref, packet["prev"])
        # The image loss adds bookkeeping keys. Keep the regularizer's input
        # dictionary stable across all steps and refresh its references per frame.
        reg_variables = dict(variables) if self.regularizer is not None else None
        return (params, variables, optimizer, reg_variables), ref

    def warmup(self, rank, mailboxes):
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        compile_s = 0.0
        try:
            # This worker only uses its assigned CUDA generator.
            with torch.random.fork_rng(devices=[self.device]):
                views, _ = load_frame_views(self, 0)
                # start_frame already copies params and Adam state. Its variables
                # dict is shallow-copied, so give it private checkpoint tensors.
                frame0 = dict(self.f0, vars=map_tensors(self.f0["vars"], torch.Tensor.clone))
                state, ref = self.start(self.first_packet(), frame0=frame0)
                if getattr(self, "regularizer", None) is not None:
                    params, _, _, reg_variables = state
                    self.sync()
                    started = time.perf_counter()
                    loss = self.regularizer(params, reg_variables, *self.indices)
                    torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
                    self.sync()
                    compile_s = time.perf_counter() - started
                todo = []
                for _ in range(5):
                    state = self.step(state, views, todo)

                if len(mailboxes) > 1:
                    # Frame 0 is reserved for warmup packets. Each rank drains
                    # one packet from its predecessor before the ready barrier.
                    send_handoff(self, state, ref, -1, mailboxes[(rank + 1) % len(mailboxes)])
                    del state, ref, views, todo, frame0
                    # A Queue feeder can fail without exiting its worker process.
                    try:
                        frame, packet = mailboxes[rank].get(timeout=120)
                    except Empty as error:
                        raise RuntimeError(f"worker {rank}: timed out waiting for warmup packet") from error
                    if frame != 0:
                        raise RuntimeError(f"worker {rank}: expected warmup packet, got frame {frame}")
                    self.upload_packet(packet)
                self.sync()
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        return compile_s

    def step(self, state, views, todo):
        params, variables, optimizer, reg_variables = state
        view = self.g0.d3.get_batch(todo, views)
        if self.regularizer is None:
            loss, variables = self.g0.d3.get_loss(params, view, variables, False)
        else:
            loss = self.image_loss(params, view, variables)
            loss = loss + self.regularizer(params, reg_variables, *self.indices)
        loss.backward()
        with torch.no_grad():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return params, variables, optimizer, reg_variables

    def snapshot(self, state):
        params, _, optimizer, _ = state
        return self.g0.full_snap(params, optimizer)

    def sync(self):
        torch.cuda.synchronize(self.device)

    def evaluate(self, params, views, frame):
        test_views = self.g0.load_views(self.seq, frame, "test")
        return self.g0.evaluate(params, views, test_views, self.cc)

    def finish(self, state, views, frame, save_dir):
        params, _, _, _ = state
        if save_dir is None:
            return self.evaluate(params, views, frame)
        np.savez(save_dir / f"{frame:04d}.npz", **{
            key: params[key].detach().cpu().numpy()
            for key in ("means3D", "unnorm_rotations", "rgb_colors")
        })
        return {}


def ms_since(start):
    return (time.perf_counter() - start) * 1000


def send_handoff(trainer, state, ref, frame, mailbox, event=None):
    start = time.perf_counter()
    packet = {"init": trainer.snapshot(state), "prev": ref}
    trainer.sync()
    copy_ms = ms_since(start)
    if isinstance(mailbox, DeviceMailbox):
        mailbox.send(packet, frame, start, copy_ms, event)
    else:
        enqueue_packet(packet, frame, (mailbox,), start, copy_ms, event)


def enqueue_packet(packet, frame, mailboxes, start, copy_ms, event):
    byte_count = 0

    def share_on_cpu(tensor):
        nonlocal byte_count
        byte_count += tensor.numel() * tensor.element_size()
        return tensor.detach().cpu().share_memory_()

    cpu_start = time.perf_counter()
    packet = map_tensors(packet, share_on_cpu)
    cpu_ms = ms_since(cpu_start)
    queue_start = time.perf_counter()
    for mailbox in mailboxes:
        mailbox.put((frame + 1, packet))
    queue_ms = ms_since(queue_start)
    if event is not None:
        event("handoff_sent", frame, send_ms=ms_since(start), bytes=byte_count,
              copy_ms=copy_ms, cpu_ms=cpu_ms, queue_ms=queue_ms)


class DeviceMailbox:
    """One ring edge of --transport d2d.

    The sender copies a packet's tensors into one of its own reusable buffers,
    one flat buffer per device, and queues views of them. A CUDA view crosses
    the process boundary as a CUDA IPC handle, so the bytes stay on the sender's
    GPU. The receiver copies them to its own device (a peer copy when the GPUs
    differ), waits for that copy, and only then acks the buffer. The sender never
    writes a buffer that has not been acked; with SLOTS buffers it waits only if
    the receiver is SLOTS packets behind. CPU tensors in the packet (Adam's step
    counters) use a buffer in shared host memory under the same rule.
    """

    SLOTS = 2
    ALIGN = 256
    ack_timeout = 120

    def __init__(self, ctx, device):
        self.inbox = ctx.Queue()
        self.acks = ctx.Queue()
        self.device = device  # CUDA index of the receiving worker
        self.__setstate__(self.__getstate__())

    def __getstate__(self):
        return {"inbox": self.inbox, "acks": self.acks, "device": self.device}

    def __setstate__(self, state):
        # Buffers belong to the sending process and are never pickled.
        self.__dict__.update(state, slots=[None] * self.SLOTS, pending=set())

    def close(self):
        self.inbox.close()
        self.acks.close()

    def join_thread(self):
        self.inbox.join_thread()
        self.acks.join_thread()

    def collect_acks(self, block):
        while True:
            try:
                slot = self.acks.get(timeout=self.ack_timeout) if block else self.acks.get_nowait()
            except Empty as error:
                if not block:
                    return
                raise RuntimeError(
                    f"d2d sender: no buffer ack after {self.ack_timeout} s") from error
            self.pending.discard(slot)
            block = False

    def acquire(self):
        self.collect_acks(block=False)
        while len(self.pending) == self.SLOTS:
            self.collect_acks(block=True)
        return min(set(range(self.SLOTS)) - self.pending)

    def buffers(self, slot, tensors):
        layout = [(tensor.device, tensor.dtype, tuple(tensor.shape)) for tensor in tensors]
        cached = self.slots[slot]
        if cached is not None and cached[0] == layout:
            return cached[1]
        offsets, sizes = [], {}
        for device, dtype, shape in layout:
            start = sizes.get(device, 0)
            offsets.append(start)
            nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            sizes[device] = start + -(-nbytes // self.ALIGN) * self.ALIGN
        flat = {}
        for device, size in sizes.items():
            flat[device] = torch.empty(max(size, self.ALIGN), dtype=torch.uint8, device=device)
            if device.type == "cpu":
                flat[device].share_memory_()
        views = []
        for (device, dtype, shape), start in zip(layout, offsets):
            nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            views.append(flat[device][start:start + nbytes].view(dtype).view(shape))
        self.slots[slot] = (layout, views)
        return views

    def send(self, packet, frame, start, copy_ms, event):
        ack_start = time.perf_counter()
        slot = self.acquire()
        ack_wait_ms = ms_since(ack_start)
        tensors = []
        map_tensors(packet, tensors.append)
        views = self.buffers(slot, tensors)
        byte_count = sum(tensor.numel() * tensor.element_size() for tensor in tensors)

        pack_start = time.perf_counter()
        cpu_ms = 0.0
        devices = set()
        with torch.no_grad():
            for view, tensor in zip(views, tensors):
                if view.device.type == "cpu":
                    cpu_start = time.perf_counter()
                    view.copy_(tensor)
                    cpu_ms += ms_since(cpu_start)
                else:
                    view.copy_(tensor)
                    devices.add(view.device)
        for device in devices:
            # The IPC event would already order the receiver's copy after this
            # one; syncing also keeps copy_ms honest and frees the snapshot.
            torch.cuda.synchronize(device)
        copy_ms += ms_since(pack_start) - cpu_ms
        remaining = iter(views)
        message = map_tensors(packet, lambda _: next(remaining))
        del packet, tensors

        queue_start = time.perf_counter()
        self.pending.add(slot)
        self.inbox.put((frame + 1, slot, message))
        queue_ms = ms_since(queue_start)
        if event is not None:
            event("handoff_sent", frame, send_ms=ms_since(start), bytes=byte_count,
                  copy_ms=copy_ms, cpu_ms=cpu_ms, queue_ms=queue_ms,
                  ack_wait_ms=ack_wait_ms, slot=slot, transport="d2d")

    def receive(self, timeout=None):
        """Return (frame, private packet, time the message arrived)."""
        frame, slot, message = self.inbox.get(timeout=timeout)
        arrived_at = time.perf_counter()
        device = torch.device("cuda", self.device)
        copied_on = set()

        def own(tensor):
            if tensor.device.type == "cpu":
                return tensor.clone()
            # A cross-device copy runs on the source GPU's stream; wait on both.
            copied_on.update((device, tensor.device))
            return tensor.to(device, copy=True)

        packet = map_tensors(message, own)
        for target in copied_on:
            torch.cuda.synchronize(target)
        # Drop every view of the sender's buffer before releasing it.
        del message
        self.acks.put(slot)
        return frame, packet, arrived_at

    def get(self, timeout=None):
        frame, packet, _ = self.receive(timeout)
        return frame, packet


def train_frame(config, rank, trainer, frame, views, load_ms, mailboxes, event,
                fail_at, save_dir, packet):
    if frame == 1:
        packet = trainer.first_packet()
    elif not config.sequential:
        wait_start = time.perf_counter()
        if isinstance(mailboxes[rank], DeviceMailbox):
            # Its own device copy and ack count as upload time, not idle time.
            incoming_frame, packet, received_at = mailboxes[rank].receive()
        else:
            incoming_frame, packet = mailboxes[rank].get()
            received_at = time.perf_counter()
        queue_wait_ms = (received_at - wait_start) * 1000
        if incoming_frame != frame:
            raise RuntimeError(f"worker {rank}: expected frame {frame}, got {incoming_frame}")
        packet = trainer.upload_packet(packet)
        upload_ms = ms_since(received_at)

    start = time.perf_counter()
    seed = config.seed * 1000 + frame
    random.seed(seed)
    torch.manual_seed(seed)
    state, ref = trainer.start(packet)
    trainer.sync()
    start_ms = ms_since(start)
    del packet
    if frame > 1 and not config.sequential:
        extra = {"transport": "d2d"} if config.transport == "d2d" else {}
        event("handoff_recv", frame, recv_ms=ms_since(received_at),
              queue_wait_ms=queue_wait_ms, upload_ms=upload_ms, start_ms=start_ms, **extra)

    todo = []
    next_packet = None
    event("frame_start", frame, load_ms=load_ms, start_ms=start_ms)
    start = time.perf_counter()
    for step in range(1, config.N + 1):
        if step == 5 and fail_at == (rank, frame):
            raise RuntimeError(f"injected failure in worker {rank}, frame {frame}, step {step}")
        state = trainer.step(state, views, todo)
        release = step == config.L and frame + 1 < config.frames
        if step == config.N or release:
            trainer.sync()
        if step == config.N:
            train_ms = ms_since(start)
            if config.sequential and release:
                next_packet = {"init": trainer.snapshot(state), "prev": ref}
                trainer.sync()
            event("frame_end", frame, train_ms=train_ms)
        if release and not config.sequential:
            send_handoff(trainer, state, ref, frame, mailboxes[frame % config.workers], event)

    finish_start = time.perf_counter()
    result = trainer.finish(state, views, frame, save_dir)
    if save_dir is None:
        event("eval_end", frame, eval_ms=ms_since(finish_start))
    return dict(result, frame=frame, seconds=train_ms / 1000), next_packet


@contextmanager
def worker_guard(parent_pid, rank, work_dir):
    try:
        # SIGKILL also reaches workers blocked in Queue.get() or native CUDA code.
        prctl = ctypes.CDLL(None, use_errno=True).prctl
        PR_SET_PDEATHSIG = 1
        if prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))
        if os.getppid() != parent_pid:
            os._exit(1)  # The launcher died before prctl was installed.
        yield
    except BaseException:
        with (work_dir / f"{rank}.traceback").open("w") as stream:
            traceback.print_exc(file=stream)
        # A failing worker may still have a queue feeder or prefetch thread blocked.
        os._exit(1)


def worker_entry(parent_pid, rank, config, mailboxes, ready, ready_at, drained,
                 work_dir, frame0_path, trainer_factory):
    with worker_guard(parent_pid, rank, work_dir):
        run_worker(rank, config, mailboxes, ready, ready_at, drained,
                   work_dir, frame0_path, trainer_factory)


def load_frame_views(trainer, frame, future=None):
    start = time.perf_counter()
    decoded = future.result() if future is not None else trainer.decode(frame)
    views = trainer.upload_views(frame, decoded)
    return views, ms_since(start)


def run_worker(rank, config, mailboxes, ready, ready_at, drained,
               work_dir, frame0_path, trainer_factory):
    if not config.sequential:
        mp.set_sharing_strategy("file_system")
    fail_worker = os.environ.get("MGPU_FAIL_WORKER")
    fail_frame = os.environ.get("MGPU_FAIL_FRAME")
    fail_at = (int(fail_worker), int(fail_frame)) if None not in (fail_worker, fail_frame) else None
    save_dir = work_dir / "params" if config.eval == "none" else None
    trainer = trainer_factory(config, rank, frame0_path)
    results = [trainer.frame0_result()] if rank == 0 else []
    warmup = getattr(trainer, "warmup", None)
    warmup_s = compile_s = 0.0
    if warmup is not None:
        start = time.perf_counter()
        compile_s = warmup(rank, mailboxes) or 0.0
        warmup_s = time.perf_counter() - start
    frames = worker_frames(rank, config.workers, config.frames)
    pool = None if config.no_prefetch else ThreadPoolExecutor(max_workers=1)
    try:
        if pool is not None and frames:
            future = pool.submit(trainer.decode, frames.start)
            views, load_ms = load_frame_views(trainer, frames.start, future)
        trainer.sync()
        ready.wait()
        if rank == 0:
            ready_at.value = time.perf_counter()

        with (work_dir / f"{rank}.events.jsonl").open("w") as events:
            def event(kind, frame, **fields):
                row = dict(ev=kind, frame=frame, worker=rank, time=time.time(), **fields)
                events.write(json.dumps(row) + "\n")

            future = packet = None
            for frame in frames:
                if pool is None or frame != frames.start:
                    views, load_ms = load_frame_views(trainer, frame, future)
                future = None
                next_frame = frame + config.workers
                if pool is not None and next_frame < config.frames:
                    future = pool.submit(trainer.decode, next_frame)

                result, packet = train_frame(config, rank, trainer, frame, views, load_ms,
                                             mailboxes, event, fail_at, save_dir, packet)
                results.append(result)
                del views
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    # Keep every sender alive until all queued tensors have been opened.
    # Its shared-memory manager may reclaim them when the sender disconnects.
    drained.wait()
    with (work_dir / f"{rank}.json").open("w") as stream:
        json.dump(dict(per_frame=results, gpu=trainer.gpu_name, gaussians=trainer.gaussians,
                       warmup_s=warmup_s, compile_s=compile_s), stream)


def timing_summary(events, config, startup_s, warmup_s=0.0, compile_s=0.0):
    by_kind = {kind: [] for kind in ("frame_start", "frame_end", "handoff_sent", "handoff_recv")}
    for event in events:
        if event["ev"] in by_kind:
            by_kind[event["ev"]].append(event)
    starts, ends = by_kind["frame_start"], by_kind["frame_end"]
    sent, received = by_kind["handoff_sent"], by_kind["handoff_recv"]
    end_times = []
    ends_by_worker = [[] for _ in range(config.workers)]
    for row in sorted(ends, key=lambda row: row["time"]):
        end_times.append(row["time"])
        ends_by_worker[row["worker"]].append(row["time"])
    stable = end_times[config.workers:-config.workers]
    intervals = [(end - start) / config.workers for times in ends_by_worker
                 for start, end in zip(times[1:], times[2:])]

    def mean(rows, key, scale=1):
        return sum(row[key] for row in rows) / (len(rows) * scale) if rows else None

    def after_first_per_worker(rows):
        seen = set()
        for row in rows:
            worker = row["worker"]
            if worker in seen:
                yield row
            seen.add(worker)

    idle = [0.0] * config.workers
    for row in received:
        idle[row["worker"]] += row["queue_wait_ms"] / 1000
    return {
        "startup_s": startup_s,
        "warmup_s": warmup_s,
        "compile_s": compile_s,
        "total_s": end_times[-1] - starts[0]["time"] if starts else 0.0,
        "frame_interval_s": (stable[-1] - stable[0]) / (len(stable) - 1) if len(stable) > 1 else None,
        "frame_interval_median_s": median(intervals) if intervals else None,
        "ms_per_step": mean(ends, "train_ms", config.N),
        "handoff_ms": None if config.sequential else {
            "send": mean(list(after_first_per_worker(sent)), "send_ms"),
            "recv": mean(list(after_first_per_worker(received)), "recv_ms"),
        },
        "handoff_bytes": sent[0]["bytes"] if sent else 0,
        "idle_s": idle,
        "load_s": mean(starts, "load_ms", 1000),
    }


def wait_for_workers(processes, work_dir):
    pending = dict(enumerate(processes))
    while pending:
        for rank, process in list(pending.items()):
            # Check waitpid via exitcode. torch_shm_manager can inherit the
            # sentinel pipe and hold it open after the worker has exited.
            exitcode = process.exitcode
            if exitcode is None:
                continue
            if exitcode == 0 and (work_dir / f"{rank}.json").is_file():
                del pending[rank]
                continue
            error = work_dir / f"{rank}.traceback"
            if error.is_file():
                raise mp.ProcessRaisedException(
                    f"\n-- Process {rank} terminated with the following error:\n{error.read_text()}",
                    rank, process.pid)
            signal_name = None
            if exitcode < 0:
                try:
                    signal_name = signal.Signals(-exitcode).name
                except ValueError:
                    signal_name = str(-exitcode)
                detail = f"signal {signal_name}"
            elif exitcode == 0:
                detail = "exit code 0 before completing its results"
            else:
                detail = f"exit code {exitcode}"
            raise mp.ProcessExitedException(f"process {rank} terminated with {detail}",
                                            rank, process.pid, exitcode, signal_name)
        if pending:
            time.sleep(0.1)


def close_workers(processes, mailboxes):
    started = [process for process in processes if process.pid is not None]
    for process in started:
        if process.is_alive():
            process.kill()
    for process in started:
        process.join()
        process.close()
    for mailbox in mailboxes:
        mailbox.close()
        mailbox.join_thread()


def launch(config, trainer_factory=DynamicTrainer):
    launched_at = time.perf_counter()
    out_dir = Path(config.out) / config.seq
    frame0_path = out_dir / "frame0.pt"
    if not frame0_path.is_file():
        raise FileNotFoundError(f"required frame-0 checkpoint missing: {frame0_path}")
    name = output_name(config)
    out_path = out_dir / f"{name}.json"

    with TemporaryDirectory(dir=out_dir, prefix=f".{name}.") as temp:
        work_dir = Path(temp)
        if config.eval == "none":
            (work_dir / "params").mkdir()
        ctx = mp.get_context("spawn")
        if config.sequential:
            mailboxes = ()
        elif config.transport == "d2d":
            mailboxes = [DeviceMailbox(ctx, device) for device in config.devices]
        else:
            mailboxes = [ctx.Queue() for _ in range(config.workers)]
        ready = ctx.Barrier(config.workers)
        ready_at = ctx.Value("d", lock=False)
        drained = ctx.Barrier(config.workers)
        processes = []
        try:
            for rank in range(config.workers):
                process = ctx.Process(target=worker_entry,
                                      args=(os.getpid(), rank, config, mailboxes, ready,
                                            ready_at, drained, work_dir, frame0_path,
                                            trainer_factory))
                processes.append(process)
                process.start()
            wait_for_workers(processes, work_dir)
        finally:
            close_workers(processes, mailboxes)

        workers, events = [], []
        for rank in range(config.workers):
            with (work_dir / f"{rank}.json").open() as stream:
                workers.append(json.load(stream))
            with (work_dir / f"{rank}.events.jsonl").open() as stream:
                events.extend(json.loads(line) for line in stream)
        events.sort(key=lambda row: row["time"])
        frames = sorted((row for worker in workers for row in worker["per_frame"]),
                        key=lambda row: row["frame"])
        summary = {
            "seq": config.seq,
            "sched": f"seqn{config.N}" if config.sequential else f"wfcN{config.N}L{config.L}",
            "frames_done": len(frames), "complete": True, "per_frame": frames,
            "config": {"N": config.N, "L": config.L, "workers": config.workers,
                       "devices": config.devices, "seed": config.seed,
                       "prefetch": not config.no_prefetch, "eval": config.eval,
                       "sequential": config.sequential, "compile": config.compile,
                       "gpu_names": [worker["gpu"] for worker in workers],
                       "torch_version": str(torch.__version__), "gaussians": workers[0]["gaussians"]},
            "timing": timing_summary(events, config, ready_at.value - launched_at,
                                     max(worker["warmup_s"] for worker in workers),
                                     max(worker["compile_s"] for worker in workers)),
        }
        if config.compile:
            summary["config"]["compile_eager_terms"] = ["background_rotation_normalization"]
        if config.transport != "queue":
            summary["config"]["transport"] = config.transport

        if config.eval == "none":
            saved = out_dir / f"params_{name}"
            saved.mkdir(exist_ok=True)
            for frame_path in (work_dir / "params").iterdir():
                frame_path.replace(saved / frame_path.name)
        events_path = work_dir / f"{name}.events.jsonl"
        with events_path.open("w") as stream:
            for event in events:
                stream.write(json.dumps(event) + "\n")
        events_path.replace(out_dir / events_path.name)
        tmp_path = work_dir / f"{name}.json.tmp"
        with tmp_path.open("w") as stream:
            json.dump(summary, stream)
        tmp_path.replace(out_path)
    return out_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--L", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sequential", action="store_true",
                        help="keep frame state on one GPU (requires --workers 1 and L = N)")
    parser.add_argument("--compile", action="store_true",
                        help="compile the temporal regularizer before training")
    parser.add_argument("--devices", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval", choices=("inline", "none"), default="inline")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--out", default=Path(__file__).resolve().parents[1] / "g0" / "out")
    parser.add_argument("--tag", default="")
    parser.add_argument("--transport", choices=("queue", "d2d"), default="queue",
                        help="move handoff packets through host shared memory (queue) "
                             "or GPU to GPU over CUDA IPC (d2d)")
    config = parser.parse_args(argv)
    if config.sequential and (config.workers != 1 or config.L != config.N):
        parser.error("--sequential requires --workers 1 and --L equal to --N")
    try:
        config.devices = [int(device) for device in config.devices.split(",")]
    except ValueError:
        parser.error("--devices must be comma-separated CUDA device indices")
    if len(config.devices) != config.workers or any(device < 0 for device in config.devices):
        parser.error("--devices must give one nonnegative device index per worker")
    if config.frames < 1 or config.workers < 1 or not 1 <= config.L <= config.N:
        parser.error("require --frames >= 1, --workers >= 1, and 1 <= L <= N")
    if config.transport == "d2d" and (config.sequential or config.workers < 2):
        # One worker would open its own CUDA IPC handle, which CUDA rejects.
        parser.error("--transport d2d requires --workers >= 2")
    return config


def terminate(signum, _):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    print(launch(parse_args()), flush=True)
