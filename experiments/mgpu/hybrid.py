"""Train round-robin frame groups with synchronous camera parallelism inside each group."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import random
import signal
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.mgpu import dp, handoff


def group_frames(group, groups, frames):
    return range(group or groups, frames, groups)


def group_ranks(group, ranks_per_group):
    start = group * ranks_per_group
    return list(range(start, start + ranks_per_group))


def output_name(config):
    compiled = "_c" if config.compile else ""
    return (f"hy_N{config.N}L{config.L}_f{config.groups}b{config.ranks_per_group}"
            f"_{config.reg}{compiled}_{config.frames}{config.tag}")


class GroupTrainer:
    def __init__(self, config, rank, device, group):
        from experiments.g0 import g0
        from experiments.mgpu.losses import gaussian_indices, image_loss

        self.g0 = g0
        self.config = config
        self.device = device
        self.group = group
        self.rank = rank
        self.batch = config.ranks_per_group
        self.local_rank = rank % self.batch
        self.camera_args = argparse.Namespace(ranks=self.batch, seq=config.seq, reg=config.reg,
                                              compile=config.compile, prefetch=not config.no_prefetch)
        self.f0 = dp.load_sequence(config.seq, config.out, device, frames=config.frames, batch=self.batch)
        self.image_loss = image_loss
        self.reg = None
        if self.batch > 1 or config.compile:
            self.reg = dp.select_regularizer(self.camera_args, self.local_rank)
        self.indices = gaussian_indices(self.f0["snap"]["params"]) if self.reg is not None else ()
        self.reg_scale = 1 / self.batch if config.reg == "replicate" else 1.0

    def loader(self):
        return dp.make_loader(self.camera_args, self.local_rank, self.device,
                              group=self.group, global_rank=self.rank)

    def first_packet(self):
        init = self.f0["snap"]
        return {"init": init, "prev": self.g0.light_of(init)}

    def upload_packet(self, packet):
        # start_frame loads the CPU Adam state, leaving non-capturable step scalars on CPU.
        params = {key: tensor.to(self.device) for key, tensor in packet["init"]["params"].items()}
        prev = {key: tensor.to(self.device) for key, tensor in packet["prev"].items()}
        return {"init": dict(packet["init"], params=params), "prev": prev}

    def start(self, packet, f0):
        init = packet["init"]
        ref = self.g0.light_of(init)
        params, variables, optimizer = self.g0.start_frame(f0, init, ref, packet["prev"], batch=self.batch)
        # Keep the compiled regularizer's dictionary keys stable while rendering adds bookkeeping.
        frame_reg = partial(self.reg, params, dict(variables), *self.indices) if self.reg is not None else None
        grad_buffer = dp.GradientBuffer(optimizer) if self.batch > 1 else None
        return (params, variables, optimizer, frame_reg, grad_buffer), ref

    def step(self, state, views, todo):
        params, variables, optimizer, frame_reg, grad_buffer = state
        if self.batch > 1:
            rank_views = dp.sample_rank_views(views, self.local_rank, self.batch, 1)
            dp.train_step(self.image_loss, params, variables, optimizer, rank_views, self.batch, frame_reg,
                          self.reg_scale, grad_buffer, group=self.group)
        else:
            view = self.g0.d3.get_batch(todo, views)
            if frame_reg is None:
                loss, _ = self.g0.d3.get_loss(params, view, variables, False)
            else:
                loss = self.image_loss(params, view, variables) + frame_reg()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def warmup(self):
        started = time.perf_counter()
        loader = self.loader()
        try:
            views = loader.get(0)
        finally:
            loader.close()
        f0 = dict(self.f0, vars=handoff.map_tensors(self.f0["vars"], torch.Tensor.clone))
        state, _ = self.start(self.first_packet(), f0)
        params, _, _, frame_reg, _ = state
        compile_s = 0.0
        if self.config.compile and frame_reg is not None:
            before = dp.sync_time()
            torch.autograd.grad(frame_reg(), tuple(params.values()), allow_unused=True)
            compile_s = dp.sync_time() - before
        # Actual frames reseed both generators before using the warmed kernels.
        random.seed(self.config.seed * 1000)
        torch.manual_seed(self.config.seed * 1000)
        todo = []
        for _ in range(5):
            self.step(state, views, todo)
        return dp.sync_time() - started, compile_s

    def train(self, state, views, ref, frame, mailboxes, event, fail_at):
        config = self.config
        params, _, optimizer, _, grad_buffer = state
        if self.batch > 1:
            dist.barrier(group=self.group, device_ids=[self.device])
        started = dp.sync_time()
        todo, next_packet, replica_diff = [], None, 0.0
        sends = frame + 1 < config.frames and (config.groups == 1 or self.local_rank == 0)
        for step in range(1, config.N + 1):
            if fail_at == (self.rank, frame, step):
                raise RuntimeError(f"Injected failure on rank {self.rank} at frame {frame}, step {step}")
            self.step(state, views, todo)
            if step == config.N:
                seconds = dp.sync_time() - started
                event("frame_end", frame, train_ms=seconds * 1000)
            if step == config.L and sends:
                send_started = time.perf_counter()
                packet = {"init": self.g0.full_snap(params, optimizer), "prev": ref}
                copy_ms = (dp.sync_time() - send_started) * 1000
                if config.groups == 1:
                    next_packet = packet
                else:
                    receivers = group_ranks((frame + 1) % config.groups, self.batch)
                    handoff.enqueue_packet(packet, frame, (mailboxes[rank] for rank in receivers),
                                           send_started, copy_ms, event)
                    del packet
            if grad_buffer is not None and (step % 50 == 0 or step == config.N):
                delta = dp.check_replicas(grad_buffer.params, self.local_rank, self.batch, frame, step, self.group)
                replica_diff = max(replica_diff, delta)
        return seconds, next_packet, replica_diff


def run_rank(rank, config, port, mailboxes, ready_at, drained, work_dir):
    batch = config.ranks_per_group
    group_index, local_rank = divmod(rank, batch)
    device = config.devices[rank]
    torch.cuda.set_device(device)
    store = dist.TCPStore(dp.MASTER_ADDR, port)
    dist.init_process_group(config.backend, store=store, rank=rank, world_size=len(config.devices))
    group = dist.group.WORLD
    if config.groups > 1:
        # Every rank creates the groups in the same order, including non-members.
        for index in range(config.groups):
            candidate = dist.new_group(group_ranks(index, batch))
            if index == group_index:
                group = candidate
        mp.set_sharing_strategy("file_system")

    trainer = GroupTrainer(config, rank, device, group)
    g0 = trainer.g0
    frames = group_frames(group_index, config.groups, config.frames)
    warmup_s, compile_s = trainer.warmup() if frames else (0.0, 0.0)
    cc = None
    if local_rank == 0 and (frames or rank == 0) and config.eval == "inline":
        cc = g0.fit_cc(trainer.f0, config.seq)
    results = []
    if rank == 0:
        initial = {}
        if cc is not None:
            initial = g0.evaluate(trainer.f0["snap"]["params"], g0.load_views(config.seq, 0, "train"),
                                  g0.load_views(config.seq, 0, "test"), cc)
        results.append(dict(initial, frame=0))

    fail_rank, fail_frame = os.getenv("MGPU_FAIL_RANK"), os.getenv("MGPU_FAIL_FRAME")
    fail_at = None if None in (fail_rank, fail_frame) else (
        int(fail_rank), int(fail_frame), int(os.getenv("MGPU_FAIL_STEP", min(5, config.N))))
    packet = trainer.first_packet() if frames and frames.start == 1 else None
    replica_max_diff = 0.0
    loader = trainer.loader()
    try:
        load_ms = 0.0
        if frames and not config.no_prefetch:
            loader.submit(frames.start)
            views = loader.get(frames.start)
            load_ms = loader.totals["load"] * 1000
        dist.barrier(device_ids=[device])
        if rank == 0:
            ready_at.value = time.perf_counter()

        with (work_dir / f"{rank}.events.jsonl").open("w") as events:
            def event(kind, frame, **fields):
                if local_rank == 0:
                    row = dict(ev=kind, frame=frame, worker=group_index, time=time.time(), **fields)
                    events.write(json.dumps(row) + "\n")

            for frame in frames:
                if config.no_prefetch or frame != frames.start:
                    load_before = loader.totals["load"]
                    views = loader.get(frame)
                    load_ms = (loader.totals["load"] - load_before) * 1000
                if frame + config.groups < config.frames:
                    loader.submit(frame + config.groups)

                incoming = config.groups > 1 and frame > 1
                if incoming:
                    waiting_at = time.perf_counter()
                    incoming_frame, packet = mailboxes[rank].get()
                    received_at = time.perf_counter()
                    if incoming_frame != frame:
                        raise RuntimeError(f"rank {rank}: expected frame {frame}, got {incoming_frame}")
                    packet = trainer.upload_packet(packet)
                    upload_ms = (dp.sync_time() - received_at) * 1000
                start = time.perf_counter()
                random.seed(config.seed * 1000 + frame)
                torch.manual_seed(config.seed * 1000 + frame)
                state, ref = trainer.start(packet, trainer.f0)
                del packet
                started_at = dp.sync_time()
                start_ms = (started_at - start) * 1000
                if incoming:
                    event("handoff_recv", frame, recv_ms=(started_at - received_at) * 1000,
                          queue_wait_ms=(received_at - waiting_at) * 1000, upload_ms=upload_ms, start_ms=start_ms)

                event("frame_start", frame, load_ms=load_ms, start_ms=start_ms)
                seconds, packet, diff = trainer.train(state, views, ref, frame, mailboxes, event, fail_at)
                replica_max_diff = max(replica_max_diff, diff)
                if local_rank == 0:
                    metrics = {}
                    if cc is not None:
                        evaluate_at = time.perf_counter()
                        metrics = g0.evaluate(state[0], views, g0.load_views(config.seq, frame, "test"), cc)
                        event("eval_end", frame, eval_ms=handoff.ms_since(evaluate_at))
                    elif config.eval == "none":
                        dp.save_params(work_dir / "params", frame, state[0])
                    results.append(dict(metrics, frame=frame, seconds=seconds))
                del state, views, ref
    finally:
        loader.close()

    # Senders stay alive until all torch shared-memory handles have been opened.
    drained.wait()
    dist.destroy_process_group()
    with (work_dir / f"{rank}.json").open("w") as stream:
        json.dump(dict(per_frame=results, gpu=torch.cuda.get_device_name(device),
                       gaussians=trainer.f0["snap"]["params"]["means3D"].shape[0],
                       warmup_s=warmup_s, compile_s=compile_s, load=loader.averages(),
                       replica_max_diff=replica_max_diff,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device)), stream)


def rank_entry(parent_pid, rank, config, port, mailboxes, ready_at, drained, work_dir):
    with handoff.worker_guard(parent_pid, rank, work_dir):
        run_rank(rank, config, port, mailboxes, ready_at, drained, work_dir)


def run_workers(config, mailboxes, ready_at, drained, work_dir):
    ctx = mp.get_context("spawn")
    processes = []
    store = dp.open_rendezvous()
    try:
        for rank in range(len(config.devices)):
            process = ctx.Process(target=rank_entry, args=(os.getpid(), rank, config, store.port,
                                                           mailboxes, ready_at, drained, work_dir))
            processes.append(process)
            process.start()
        handoff.wait_for_workers(processes, work_dir)
    except (mp.ProcessRaisedException, mp.ProcessExitedException) as error:
        # The initiating rank can fail before a peer reports a broken collective.
        # Keep the initiating traceback even if the supervisor observed the peer first.
        for path in sorted(work_dir.glob("*.traceback")):
            if path.stem != str(error.error_index):
                print(f"Rank {path.stem} also failed:\n{path.read_text()}", file=sys.stderr, flush=True)
        raise
    finally:
        handoff.close_workers(processes, mailboxes)
        del store


def timing_summary(events, ranks, config, startup_s):
    settings = argparse.Namespace(N=config.N, workers=config.groups, sequential=config.groups == 1)
    timing = handoff.timing_summary(events, settings, startup_s,
                                    max(row["warmup_s"] for row in ranks),
                                    max(row["compile_s"] for row in ranks))
    # Events are ordered by time. Use the same trimmed population for both interval statistics.
    ends = [row["time"] for row in events if row["ev"] == "frame_end"]
    stable = ends[config.groups:-config.groups]
    gaps = [end - start for start, end in zip(stable, stable[1:])]
    timing["frame_interval_median_s"] = median(gaps) if gaps else None
    timing.update(zip(("load_wait_s", "upload_s", "decode_s", "exchange_s"),
                      (max(row["load"][index] for row in ranks) for index in range(1, 5))))
    timing["replica_max_diff"] = max(row["replica_max_diff"] for row in ranks)
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        timing[key] = [row[key] for row in ranks]
    return timing


def launch(config):
    launched_at = time.perf_counter()
    out_dir = config.out / config.seq
    checkpoint = out_dir / "frame0.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"required frame-0 checkpoint missing: {checkpoint}")
    name = output_name(config)
    out_path = out_dir / f"{name}.json"
    with TemporaryDirectory(dir=out_dir, prefix=f".{name}.") as temp:
        work_dir = Path(temp)
        if config.eval == "none":
            (work_dir / "params").mkdir()
        ctx = mp.get_context("spawn")
        count = len(config.devices)
        mailboxes = [ctx.Queue() for _ in range(count)] if config.groups > 1 else ()
        ready_at = ctx.Value("d", lock=False)
        drained = ctx.Barrier(count)
        run_workers(config, mailboxes, ready_at, drained, work_dir)

        ranks = [json.loads((work_dir / f"{rank}.json").read_text()) for rank in range(count)]
        events = sorted((json.loads(line) for path in work_dir.glob("*.events.jsonl")
                         for line in path.read_text().splitlines()), key=lambda row: row["time"])
        frames = sorted((row for rank in ranks for row in rank["per_frame"]), key=lambda row: row["frame"])
        settings = {**vars(config), "F": config.groups, "B": config.ranks_per_group,
                    "prefetch": not config.no_prefetch, "gpu_names": [row["gpu"] for row in ranks],
                    "torch_version": str(torch.__version__), "gaussians": ranks[0]["gaussians"]}
        del settings["out"]
        if config.compile:
            settings["compile_eager_terms"] = ["background_rotation_normalization"]
        result = dict(seq=config.seq, sched=f"wfcN{config.N}L{config.L}b{config.ranks_per_group}",
                      frames_done=len(frames), complete=True, per_frame=frames, config=settings,
                      timing=timing_summary(events, ranks, config, ready_at.value - launched_at))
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
        dp.write_result(out_path, result)
    return out_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--ranks-per-group", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--L", type=int, required=True)
    parser.add_argument("--reg", choices=("shard", "replicate", "rank0"), default="shard")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--devices", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval", choices=("inline", "none", "skip"), default="inline")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--out", type=Path, default=dp.DEFAULT_OUT)
    parser.add_argument("--tag", default="")
    config = parser.parse_args(argv)
    if min(config.frames, config.groups, config.ranks_per_group) < 1 or not 1 <= config.L <= config.N:
        parser.error("require positive --frames, --groups, --ranks-per-group and 1 <= L <= N")
    count = config.groups * config.ranks_per_group
    if config.devices is None:
        config.devices = list(range(count))
    if len(config.devices) != count or min(config.devices) < 0:
        parser.error("--devices must supply one nonnegative CUDA index per rank")
    if config.backend == "nccl" and len(set(config.devices)) != count:
        parser.error("--backend nccl requires distinct CUDA devices")
    return config


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handoff.terminate)
    print(launch(parse_args()), flush=True)
