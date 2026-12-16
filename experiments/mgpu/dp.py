"""Synchronous camera data parallelism for frames after frame zero."""

import argparse
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "g0" / "out"
MASTER_ADDR = "127.0.0.1"
SEGMENTS = ("image_fwd", "reg_fwd", "backward", "pack", "allreduce", "unpack", "adam")


def schedule_and_filename(ranks, steps, reg, compile_reg, adam, frames, tag, views_per_rank=1):
    batch = f"b{ranks * views_per_rank}N{steps}"
    layout = f"_r{ranks}v{views_per_rank}" if views_per_rank > 1 else ""
    adam = "" if adam == "none" else adam
    compiled = "_c" if compile_reg else ""
    scaled = f"_adam{adam}" if adam else ""
    return batch + adam, f"dp_{batch}{layout}_{reg}{compiled}{scaled}_{frames}{tag}.json"


def open_rendezvous():
    # Let the OS choose the port and hold it open until every spawned rank exits.
    return dist.TCPStore(MASTER_ADDR, 0, is_master=True)


class ViewPrefetcher:
    """Decode the next frame's training images on one background thread.

    The thread only runs `decode` (PIL and numpy on the CPU). It never touches
    CUDA, torch.distributed, Python's `random` or torch's RNG, so sampling is
    unchanged. `get` re-raises a decode failure in the calling thread and decodes
    synchronously when the frame was not submitted, so it can never wait forever.

    `agree(ok)` (optional) is a collective returning True only when every rank
    decoded successfully. It runs on the main thread before any data collective,
    so a decode failure on one rank makes every rank raise instead of leaving the
    others blocked in a later all_gather.
    """

    def __init__(self, decode, upload, enabled=True, agree=None, clock=None):
        self.decode, self.upload, self.agree = decode, upload, agree
        self.clock = clock or sync_time
        self.pool = ThreadPoolExecutor(max_workers=1) if enabled else None
        self.futures = {}
        self.totals = dict(load=0.0, wait=0.0, upload=0.0, decode=0.0, exchange=0.0)
        self.count = 0

    def _decode(self, frame):
        if self.decode is None:
            return None, 0.0
        started = time.perf_counter()
        decoded = self.decode(frame)
        return decoded, time.perf_counter() - started

    def submit(self, frame):
        if self.pool is not None and frame not in self.futures:
            self.futures[frame] = self.pool.submit(self._decode, frame)

    def get(self, frame):
        started = self.clock()
        future = self.futures.pop(frame, None)
        error = None
        try:
            decoded, decode_s = future.result() if future is not None else self._decode(frame)
        except Exception as caught:  # reported to the other ranks first
            error, decoded, decode_s = caught, None, 0.0
        if self.agree is not None and not self.agree(error is None):
            raise error or RuntimeError(f"another rank failed to decode frame {frame}")
        if error is not None:
            raise error
        waited = self.clock()
        views = self.upload(frame, decoded)
        uploaded = self.clock()
        for key, value in (("load", uploaded - started), ("wait", waited - started),
                           ("upload", uploaded - waited), ("decode", decode_s)):
            self.totals[key] += value
        self.count += 1
        return views

    def averages(self):
        return [self.totals[key] / max(1, self.count)
                for key in ("load", "wait", "upload", "decode", "exchange")]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


def pack_share(share, slots, height, width):
    """Pad this rank's decoded cameras into fixed-size uint8 CPU tensors for all_gather."""
    rgb = torch.zeros(slots, height, width, 3, dtype=torch.uint8)
    seg = torch.zeros(slots, height, width, dtype=torch.uint8)
    for slot, (image, mask) in enumerate(share):
        rgb[slot].copy_(image)
        seg[slot].copy_(mask)
    return rgb, seg


def exchange_views(packed, count, ranks, device, clock=None, group=None):
    """All-gather every rank's uint8 share; return (cameras in original order, seconds).

    Camera c lives in rank c % ranks, slot c // ranks (the shares were taken as
    cameras[rank::ranks]); padding slots from uneven splits are dropped.
    """
    clock = clock or sync_time
    started = clock()
    rgb, seg = (tensor.to(device) for tensor in packed)
    rgbs = [torch.empty_like(rgb) for _ in range(ranks)]
    segs = [torch.empty_like(seg) for _ in range(ranks)]
    dist.all_gather(rgbs, rgb, group=group)
    dist.all_gather(segs, seg, group=group)
    cameras = [(rgbs[c % ranks][c // ranks], segs[c % ranks][c // ranks]) for c in range(count)]
    return cameras, clock() - started


def all_ranks_ok(device, group=None):
    def agree(ok):
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        return flag.item() == 1
    return agree


def make_loader(args, rank, device, *, group=None, global_rank=None):
    """Build this rank's view loader (g0.META must already be loaded)."""
    from experiments.g0 import g0

    if not args.prefetch and group is None:
        # Old path: every rank loads every camera synchronously with g0.load_views.
        return ViewPrefetcher(None, lambda frame, _: g0.load_views(args.seq, frame, "train"),
                              enabled=False)
    from experiments.mgpu.handoff import decode_train_views, upload_train_views

    cuda = torch.device("cuda", device)
    md = g0.META["train"]
    fail_decode = os.getenv("MGPU_FAIL_DECODE")  # "<rank>:<frame>", for tests
    fail_decode = tuple(map(int, fail_decode.split(":"))) if fail_decode else None
    decode_rank = rank if global_rank is None else global_rank

    def decode(frame):
        # Background thread: CPU only, no CUDA, no dist, no RNG. Each rank decodes
        # cameras rank::ranks; the others arrive through exchange_views.
        if fail_decode == (decode_rank, frame):
            raise RuntimeError(f"Injected decode failure on rank {decode_rank} at frame {frame}")
        names = {frame: md["fn"][frame][rank::args.ranks]}
        share = decode_train_views(g0.DATA, args.seq, frame, {"fn": names})
        if args.ranks == 1:
            return share
        return pack_share(share, -(-len(md["fn"][frame]) // args.ranks), md["h"], md["w"])

    def upload(frame, decoded):
        if args.ranks > 1:
            # exchange_s covers the all_gather (on gloo, staged through the CPU by gloo).
            decoded, seconds = exchange_views(decoded, len(md["fn"][frame]), args.ranks, cuda, group=group)
            loader.totals["exchange"] += seconds
        return upload_train_views(g0, frame, decoded, cuda)

    loader = ViewPrefetcher(decode, upload, enabled=args.prefetch,
                            agree=all_ranks_ok(cuda, group) if args.ranks > 1 else None)
    return loader


def frame_intervals(ends, evals):
    """Gaps between consecutive training-end stamps minus the earlier frame's rank-0 evaluation.

    ends[i] is when frame i finished training (rank 0 clock); evals[i] is the time
    rank 0 then spent evaluating or saving, which every other rank waits out at the
    next frame's barrier. The gap still contains loading, upload, start_frame and
    that barrier's own synchronization, but not the evaluation itself.
    """
    return [ends[i] - ends[i - 1] - evals[i - 1] for i in range(1, len(ends))]


def save_params(directory, frame, params):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"{frame:04d}.npz", **{
        key: params[key].detach().cpu().numpy()
        for key in ("means3D", "unnorm_rotations", "rgb_colors")})


def load_sequence(seq, out, device, *, frames=None, batch=1):
    from experiments.g0 import g0

    g0.META = {}
    for split in ("train", "test"):
        with open(Path(g0.DATA) / seq / f"{split}_meta.json") as stream:
            g0.META[split] = json.load(stream)

    for frame, cameras in enumerate(g0.META["train"]["fn"][:frames]):
        if batch > len(cameras):
            raise ValueError(f"--ranks × --views-per-rank ({batch}) exceeds the {len(cameras)} "
                             f"training cameras in frame {frame}")

    def map_storage(storage, location):
        # Adam's scalar step tensors are saved on the CPU.
        return storage.cuda(device) if location.startswith("cuda") else None

    return torch.load(out / seq / "frame0.pt", map_location=map_storage, weights_only=False)


class GradientBuffer:
    def __init__(self, optimizer):
        self.params = [p for group in optimizer.param_groups if group["lr"] > 0
                       for p in group["params"]]
        sizes = [p.numel() for p in self.params]
        self.flat = self.params[0].new_empty(sum(sizes))
        self.chunks = self.flat.split(sizes)

    def pack(self):
        for param, chunk in zip(self.params, self.chunks):
            if param.grad is None:
                chunk.zero_()
            else:
                chunk.copy_(param.grad.reshape(-1))

    def unpack(self):
        for param, chunk in zip(self.params, self.chunks):
            # The optimizer consumes these views before the next pack.
            param.grad = chunk.view_as(param)


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class StepProfile:
    def __init__(self):
        self.totals = dict.fromkeys(SEGMENTS, 0.0)
        self.steps = 0
        self.started = 0.0

    def start(self):
        self.steps += 1
        self.started = sync_time()

    def mark(self, segment, ran=True):
        now = sync_time()
        if ran:
            self.totals[segment] += now - self.started
        self.started = now

    def averages(self):
        return [value * 1e3 / max(1, self.steps) for value in self.totals.values()]


def gather(tensor, ranks, group=None):
    received = [torch.empty_like(tensor) for _ in range(ranks)]
    dist.all_gather(received, tensor, group=group)
    return torch.stack(received)


@torch.no_grad()
def check_replicas(params, rank, ranks, frame, step, group=None):
    totals = torch.stack([p.sum(dtype=torch.float64) for p in params])
    totals = gather(totals, ranks, group)
    diff = (totals.amax(dim=0) - totals.amin(dim=0)).amax().item()
    if diff != 0 and rank == 0:
        print(f"WARNING: replica checksum difference {diff:.6g} at frame {frame}, step {step}", flush=True)
    if not math.isfinite(diff) or diff > 1e-3:
        raise RuntimeError(f"Replica checksum difference {diff:.6g} at frame {frame}, step {step}")
    return diff


def write_result(path, result):
    # An independent temp file also keeps runs with the same output name atomic.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp_path = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(result, stream, indent=1)
            stream.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def select_regularizer(args, rank):
    from experiments.mgpu.losses import COMPILE_MODE, regularizer, regularizer_shard

    if args.reg == "rank0" and rank != 0:
        return None
    reg = regularizer_shard if args.reg == "shard" else regularizer
    if args.compile:
        reg = torch.compile(reg, mode=COMPILE_MODE)
    if args.reg == "shard":
        reg = partial(reg, rank=rank, ranks=args.ranks)
    return reg


def sample_rank_views(views, rank, ranks, views_per_rank):
    sampled = random.sample(views, ranks * views_per_rank)
    start = rank * views_per_rank
    return sampled[start:start + views_per_rank]


def backward_multiview(image_loss, params, variables, views, batch, frame_reg, reg_scale, measured):
    # image_fwd sums all camera forwards, reg_fwd covers the single regularizer
    # forward, and backward sums all camera backwards and the regularizer backward.
    for view in views:
        loss = image_loss(params, view, variables) / batch
        if measured:
            measured.mark("image_fwd")
        loss.backward()
        if measured:
            measured.mark("backward")
        del loss
    if frame_reg is not None:
        loss = frame_reg() * reg_scale
        if measured:
            measured.mark("reg_fwd")
        loss.backward()
        if measured:
            measured.mark("backward")


def train_step(image_loss, params, variables, optimizer, rank_views, batch, frame_reg, reg_scale,
               grad_buffer, measured=None, group=None):
    if len(rank_views) == 1:
        loss = image_loss(params, rank_views[0], variables) / batch
        if measured:
            measured.mark("image_fwd")
        if frame_reg is not None:
            loss = loss + frame_reg() * reg_scale
        if measured:
            measured.mark("reg_fwd", ran=frame_reg is not None)
        loss.backward()
        if measured:
            measured.mark("backward")
    else:
        backward_multiview(image_loss, params, variables, rank_views, batch, frame_reg, reg_scale, measured)
    grad_buffer.pack()
    if measured:
        measured.mark("pack")
    dist.all_reduce(grad_buffer.flat, op=dist.ReduceOp.SUM, group=group)
    if measured:
        measured.mark("allreduce")
    grad_buffer.unpack()
    if measured:
        measured.mark("unpack")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if measured:
        measured.mark("adam")


def train_frame(args, rank, frame, params, variables, optimizer, views, frame_reg,
                grad_buffer, profile, fail_at):
    from experiments.mgpu.losses import image_loss

    replica_max_diff = 0.0
    reg_scale = 1.0 / args.ranks if args.reg == "replicate" else 1.0
    batch = args.ranks * args.views_per_rank
    dist.barrier(device_ids=[args.devices[rank]])
    started = sync_time()
    for step in range(1, args.steps + 1):
        if args.views_per_rank == 1:
            rank_views = [random.sample(views, args.ranks)[rank]]
        else:
            rank_views = sample_rank_views(views, rank, args.ranks, args.views_per_rank)
        if fail_at == (rank, step):
            raise RuntimeError(f"Injected failure on rank {rank} at step {step}")
        measured = profile if step > 10 else None
        if measured:
            measured.start()

        train_step(image_loss, params, variables, optimizer, rank_views, batch, frame_reg, reg_scale,
                   grad_buffer, measured)

        if step % 50 == 0 and step < args.steps:
            diff = check_replicas(grad_buffer.params, rank, args.ranks, frame, step)
            replica_max_diff = max(replica_max_diff, diff)
    seconds = sync_time() - started
    diff = check_replicas(grad_buffer.params, rank, args.ranks, frame, args.steps)
    return seconds, max(replica_max_diff, diff)


def train(args, rank, device):
    from experiments.g0 import g0
    from experiments.mgpu.losses import gaussian_indices

    fail_rank, fail_step = os.getenv("MGPU_FAIL_RANK"), os.getenv("MGPU_FAIL_STEP")
    fail_at = (int(fail_rank), int(fail_step)) if fail_rank is not None and fail_step is not None else None
    batch = args.ranks * args.views_per_rank
    f0 = load_sequence(args.seq, args.out, device, frames=args.frames, batch=batch)
    init = f0["snap"]
    indices = gaussian_indices(init["params"])
    prev = g0.light_of(init)
    reg = select_regularizer(args, rank)
    profile = StepProfile() if args.profile else None
    results = []
    compile_seconds = replica_max_diff = 0.0
    # Only "inline" evaluates, and only then is the frame interval biased: the
    # background decoder runs for free during rank 0's evaluation. Use --eval skip
    # for any speed measurement; "none" keeps NPZ saving inside the interval.
    evaluating = args.eval == "inline"
    loader = make_loader(args, rank, device)
    # Name the NPZ directory after the result file, like handoff's params_<name>.
    stem = schedule_and_filename(args.ranks, args.steps, args.reg, args.compile, args.adam,
                                 args.frames, args.tag, args.views_per_rank)[1][:-len(".json")]
    params_dir = args.out / args.seq / f"params_{stem}"
    if args.prefetch and args.frames > 1:
        loader.submit(1)
    if rank == 0 and evaluating:
        cc = g0.fit_cc(f0, args.seq)
        results.append(dict(g0.evaluate(init["params"], g0.load_views(args.seq, 0, "train"),
                                        g0.load_views(args.seq, 0, "test"), cc), frame=0))
    elif rank == 0:
        results.append({"frame": 0})
    ends, eval_seconds = [], []

    buffer_bytes = 0
    for frame in range(1, args.frames):
        random.seed(args.seed * 1000 + frame)
        torch.manual_seed(args.seed * 1000 + frame)
        views = loader.get(frame)
        if args.prefetch and frame + 1 < args.frames:
            loader.submit(frame + 1)
        ref = g0.light_of(init)
        adam = None if args.adam == "none" else args.adam
        params, variables, optimizer = g0.start_frame(f0, init, ref, prev, 1.0, 1.0, adam, batch)
        grad_buffer = GradientBuffer(optimizer)
        buffer_bytes = grad_buffer.flat.nbytes

        # Image bookkeeping adds keys to variables after warmup. Keep the
        # regularizer's input dictionary stable for torch.compile.
        frame_reg = partial(reg, params, dict(variables), *indices) if reg is not None else None
        if frame == 1 and args.compile and frame_reg is not None:
            started = sync_time()
            torch.autograd.grad(frame_reg(), grad_buffer.params)
            compile_seconds = sync_time() - started

        seconds, diff = train_frame(args, rank, frame, params, variables, optimizer, views,
                                    frame_reg, grad_buffer, profile, fail_at)
        replica_max_diff = max(replica_max_diff, diff)
        init = g0.full_snap(params, optimizer)
        prev = ref
        if rank == 0:
            ends.append(sync_time())
            if evaluating:
                test_views = g0.load_views(args.seq, frame, "test")
                results.append(dict(g0.evaluate(params, views, test_views, cc), frame=frame, seconds=seconds))
                print(f"[{args.seq}] frame {frame}: {seconds:.3f}s train, "
                      f"test_psnr_cc={results[-1]['test_psnr_cc']:.4f}", flush=True)
                del test_views
            else:
                if args.eval == "none":
                    save_params(params_dir, frame, params)
                results.append(dict(frame=frame, seconds=seconds))
                print(f"[{args.seq}] frame {frame}: {seconds:.3f}s train", flush=True)
            # Only inline evaluation is subtracted; NPZ saving stays in the interval.
            eval_seconds.append(sync_time() - ends[-1] if evaluating else 0.0)
        del views, params, variables, optimizer, grad_buffer, frame_reg

    loader.close()
    rank_timing = [compile_seconds, *loader.averages()]
    if profile:
        rank_timing.extend(profile.averages())
    timings = gather(torch.tensor(rank_timing, device=f"cuda:{device}", dtype=torch.float64), args.ranks)
    if rank == 0:
        sched, filename = schedule_and_filename(args.ranks, args.steps, args.reg, args.compile,
                                                 args.adam, args.frames, args.tag, args.views_per_rank)
        timed_frames = results[2:]
        # Frame 1 follows compile warmup, so intervals start at frame 2. Inline
        # evaluation on rank 0 is subtracted (biased, see above); see frame_intervals.
        intervals = frame_intervals(ends, eval_seconds)
        load = timings[:, 1:6].amax(dim=0).tolist()
        timing = {
            "ms_per_step": (1e3 * sum(ev["seconds"] for ev in timed_frames) / (len(timed_frames) * args.steps)
                            if timed_frames else None),
            # load_s is the wait for decoded images plus their upload (the whole
            # synchronous load with --no-prefetch). Averages are over all frames;
            # the max over ranks is reported.
            "load_s": load[0] if loader.count else None,
            "load_wait_s": load[1] if loader.count else None,
            "upload_s": load[2] if loader.count else None,
            "decode_s": load[3] if loader.count else None,
            "exchange_s": load[4] if loader.count else None,
            "interval_biased": evaluating,
            "frame_interval_s": sum(intervals) / len(intervals) if intervals else None,
            "frame_interval_median_s": sorted(intervals)[len(intervals) // 2] if intervals else None,
            "compile_s": timings[:, 0].max().item(),
            "grad_buffer_bytes": buffer_bytes,
            "replica_max_diff": replica_max_diff,
        }
        if profile:
            timing["segments_ms"] = {
                "per_rank": [dict(zip(SEGMENTS, row)) for row in timings[:, 6:].tolist()],
                "max": dict(zip(SEGMENTS, timings[:, 6:].amax(dim=0).tolist())),
            }
        config = {key: getattr(args, key) for key in ("ranks", "devices", "backend", "reg", "compile",
                                                      "adam", "seed", "profile", "views_per_rank",
                                                      "prefetch", "eval")}
        config.update(gpu_names=[torch.cuda.get_device_name(dev) for dev in args.devices],
                      torch=torch.__version__, gaussians=f0["snap"]["params"]["means3D"].shape[0])
        if args.compile:
            config["compile_eager_terms"] = ["background_rotation_normalization"]
        path = args.out / args.seq / filename
        write_result(path, dict(seq=args.seq, sched=sched, frames_done=len(results), complete=True,
                                per_frame=results, config=config, timing=timing))
        print(f"wrote {path}", flush=True)


def run_rank(rank, args):
    device = args.devices[rank]
    try:
        torch.cuda.set_device(device)
        store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]))
        dist.init_process_group(args.backend, store=store, rank=rank, world_size=args.ranks)
        # Let spawn report failures promptly, before any collective teardown.
        train(args, rank, device)
        dist.destroy_process_group()
    except (KeyboardInterrupt, SystemExit) as error:
        raise RuntimeError(f"Rank {rank} exited before training completed") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--views-per-rank", type=int, default=1)
    parser.add_argument("--devices", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("--backend", choices=("auto", "nccl", "gloo"), default="auto")
    parser.add_argument("--reg", choices=("replicate", "rank0", "shard"), default="replicate")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--adam", choices=("none", "g", "e"), default="none")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                        help="load each frame's training images synchronously (old path)")
    parser.add_argument("--eval", choices=("inline", "none", "skip"), default="inline",
                        help="inline: evaluate every frame (frame_interval is biased); none: no "
                             "evaluation, save per-frame params as NPZ; skip: neither (use for timing)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if min(args.frames, args.steps, args.ranks) < 1:
        parser.error("--frames, --steps and --ranks must be positive")
    if args.views_per_rank < 1:
        parser.error("--views-per-rank must be positive")
    if args.devices is None:
        args.devices = list(range(args.ranks))
    if len(args.devices) != args.ranks or min(args.devices) < 0:
        parser.error("--devices must supply one nonnegative CUDA device index per rank")
    if args.backend == "auto":
        args.backend = "nccl" if len(set(args.devices)) == args.ranks else "gloo"
    checkpoint = args.out / args.seq / "frame0.pt"
    if not checkpoint.is_file():
        parser.error(f"missing frame-0 checkpoint: {checkpoint}")
    store = open_rendezvous()
    try:
        os.environ["MASTER_ADDR"] = MASTER_ADDR
        os.environ["MASTER_PORT"] = str(store.port)
        mp.spawn(run_rank, args=(args,), nprocs=args.ranks, join=True)
    finally:
        del store


if __name__ == "__main__":
    main()
