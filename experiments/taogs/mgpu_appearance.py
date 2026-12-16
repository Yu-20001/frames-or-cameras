#!/usr/bin/env python3
"""Camera-split (data-parallel) appearance training of TaoGS on P processes / GPUs.

Every rank sets up TaoGS as cam_appearance.py does. In every appearance step all ranks draw the same
P different training cameras (same random stream, without replacement), rank r renders only camera r
and computes its image loss, and the gradients are summed across ranks. This equals the single-GPU
step with B = P cameras of cam_appearance.py: mean image loss plus the regulariser once.

  --reg replicate  every rank evaluates the full regulariser (appearace_graph.compute_loss);
                   local loss = (image loss + regulariser) / P, then all-reduce SUM.
  --reg shard      the two per-Gaussian sums (rigid and scaling terms) are split into P contiguous
                   row ranges, one per rank. The four "regular" L2-norm terms are not sums over
                   rows, so every rank evaluates them in full and adds 1/P of them.
                   local loss = image loss / P + regulariser share, then all-reduce SUM.

No TaoGS file is modified. Two blocks of train.training_appearance are replaced in its source text,
which is then exec'd in train's namespace: (1) camera pick up to the backward pass, which gains the
all-reduce, and (2) the optimizer step, only to time it. Scene and GaussianModel.save_ply are wrapped
(load timing; atomic writes, replica check, only rank 0 writes the frame checkpoints).

Output (same layout as cam_appearance.py, so eval_taogs.py works), written by rank 0:
  OUT/appearance/ckt/point_cloud_<t>.ply   final state of frame t
  OUT/timing.jsonl                         one line per trained frame
  OUT/result.json                          config, per-frame timing, optional time breakdown
  OUT/training_appearance.diff             the source change that was exec'd
  OUT/rank<r>.log                          stdout/stderr of rank r > 0
  OUT/cameras.rank<r>.jsonl                (--log-cameras) camera draws of every step
Frame t starts from the finished state of frame t-1; frame 0 and all motion results come from --base.
Interrupted runs continue from the last finished frame. TAOGS_ROOT overrides the TaoGS checkout.

usage: mgpu_appearance.py --ranks 2 --base RUNS/base --prepared DATA/prepared --out RUNS/dp --frames 4 --n 625
"""
import argparse
import ctypes
import difflib
import inspect
import json
import os
import shutil
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MASTER_ADDR = "127.0.0.1"
SEGMENTS = ("render", "image_fwd", "reg_fwd", "backward", "pack", "allreduce", "unpack", "adam", "other")
PROFILE_SKIP = 10  # steps per frame left out of the breakdown, as in experiments/mgpu/dp.py


def taogs_root():
    return Path(os.environ.get("TAOGS_ROOT") or HERE / "third_party" / "TaoGS").resolve()


# ---- pure helpers (unit tested) -----------------------------------------------------------------------------
def pick_cameras(stack, all_cameras, count, randint):
    """Draw `count` different cameras exactly as cam_appearance.py does.

    `stack` is the list of cameras not drawn yet (or None); `all_cameras()` returns a fresh list.
    Returns (picked, stack). Every rank calls this with the same random stream.
    """
    picked = []
    for _ in range(count):
        if not stack:
            stack = all_cameras()
            assert count <= len(stack), "more cameras per step than training cameras"
        # without replacement as before; after a refill, skip the cameras this step already has
        free = [i for i, c in enumerate(stack) if all(c is not p for p in picked)]
        picked.append(stack.pop(free[randint(0, len(free) - 1)]))
    return picked, stack


def shard_rows(total, rank, ranks):
    """Contiguous row range of `rank`; the ranges of all ranks partition range(total)."""
    return slice(total * rank // ranks, total * (rank + 1) // ranks)


def regularizer_shard(graph, gaussians, lossp, rank, ranks):
    """Rank's share of node_graph.compute_loss(gaussians, lossp, is_start_frame=False).

    The shares of all ranks add up to the full loss (and so do their gradients).
    """
    import torch
    import torch.nn.functional as F
    from utils.graph_utils import build_rotation, norm_quaternion, quaternion_multiply

    for name in ("isotropic_term", "father_graph_term", "repulsion_term"):
        assert not getattr(lossp, name), f"--reg shard does not implement {name}"
    loss = 0
    loss_info = {}
    if lossp.scaling_term:
        # thresholds come from all Gaussians (as in scaling_control_loss); only the sum is split
        scales = gaussians.get_scaling
        average = scales.mean().detach()
        upper = max(average * lossp.scaling_threshold, 0.022)
        lower = min(average * 0.2, 0.0009)
        largest = scales[shard_rows(scales.shape[0], rank, ranks)].max(axis=1)[0]
        term = lossp.alpha_scaling * (F.relu(largest - upper).sum() + F.relu(lower - largest).sum())
        loss_info["scaling"] = term.item()
        loss += term
    if lossp.graph_term:
        xyz = gaussians.get_xyz
        rows = shard_rows(xyz.shape[0], rank, ranks)
        rotations = gaussians.rotation_activation(gaussians.get_rotation_ori[rows])
        relative = norm_quaternion(quaternion_multiply(norm_quaternion(rotations), graph.pre_rotations_inv[rows]))
        current = xyz[rows].unsqueeze(1) - xyz[graph.indices_[rows]]
        offset = torch.einsum("bij,bnj->bni", build_rotation(relative), graph.prev_diff[rows]) - current
        term = lossp.alpha_rigid * torch.sum((graph.graph_weights_[rows] * offset ** 2).sum(2).sum(1))
        loss_info["rigid"] = term.item()
        loss += term
    if lossp.regular_term:
        position, color = graph.compute_regular_loss(gaussians)
        position = lossp.alpha_regular * lossp.alpha_regular_position * position / ranks
        color = lossp.alpha_regular * color / ranks
        loss_info["reg_pos"] = position.item()
        loss_info["reg_col"] = color.item()
        loss += position + color
    return loss, loss_info


def merge_frames(old, new):
    """Per-frame records of earlier launches and this one, one per frame (the newest wins)."""
    frames = {record["frame"]: record for record in [*old, *new]}
    return [frames[t] for t in sorted(frames)]


def build_result(config, per_frame, frames):
    """The result json: per-frame records plus a summary over the trained frames."""
    per_frame = merge_frames(per_frame, [])
    done = {record["frame"] for record in per_frame}

    def mean(key):
        values = [record[key] for record in per_frame if record.get(key) is not None]
        return sum(values) / len(values) if values else None

    timing = {key: mean(key) for key in ("seconds", "rebuild_seconds", "train_seconds", "load_s",
                                          "loop_seconds", "ms_per_step")}
    timing["replica_max_diff"] = max((record["replica_max_diff"] for record in per_frame), default=None)
    profiled = [record["segments_ms"] for record in per_frame if record.get("segments_ms")]
    if profiled:
        ranks = len(profiled[0]["per_rank"])
        per_rank = [{s: sum(f["per_rank"][r][s] for f in profiled) / len(profiled) for s in SEGMENTS}
                    for r in range(ranks)]
        timing["segments_ms"] = {"per_rank": per_rank,
                                  "max": {s: max(row[s] for row in per_rank) for s in SEGMENTS}}
    return dict(sched=f"b{config['ranks']}N{config['steps']}", config=config, frames=frames,
                frames_done=1 + len(done), complete=set(range(1, frames)) <= done,
                per_frame=per_frame, timing=timing)


# ---- the training change ------------------------------------------------------------------------------------
BEGIN = "        # Pick a random Camera\n"
END = "        iter_end.record()\n"
NEW_BLOCK = '''\
        # Pick MGPU.ranks different cameras (the same on every rank); this rank renders one of them
        assert not is_start_frame, "densification statistics are per camera; only later frames are supported"
        MGPU.begin(iteration)
        picked, viewpoint_stack = MGPU.pick(viewpoint_stack, lambda: scene.getTrainCameras().copy(), randint)
        viewpoint_cam = picked[MGPU.rank]
        MGPU.mark("other")
        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        render_canonical = render_taming(viewpoint_cam, appearance_gaussian, pipe, background)
        image_canonical , viewspace_point_tensor, visibility_filter, radii = render_canonical["render"], render_canonical["viewspace_points"], render_canonical["visibility_filter"], render_canonical["radii"]
        MGPU.mark("render")
        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image_canonical, gt_image)
        ssim_weight = opt.lambda_dssim
        use_ssim = is_start_frame or args.ssim
        if use_ssim:
            ssim_value = fast_ssim(image_canonical, gt_image)
            loss = (1.0 - ssim_weight) * Ll1 + ssim_weight * (1.0 - ssim_value)
        else:
            loss = Ll1

        loss_info = {}
        loss_info["rgb_loss"] = loss.item()
        MGPU.mark("image_fwd")
        loss, reg_loss_info = MGPU.total_loss(loss, appearace_graph, appearance_gaussian, lossp, is_start_frame)
        loss_info.update(reg_loss_info)
        MGPU.mark("reg_fwd")
        loss.backward()
        MGPU.mark("backward")
        MGPU.sync_gradients(appearance_gaussian)
        iter_end.record()
'''
STEP_BEGIN = "            if iteration < opt.iterations:\n                    appearance_gaussian.optimizer.step()\n"
STEP_END = "                    appearance_gaussian.optimizer.zero_grad(set_to_none = True)\n"
NEW_STEP = '''\
            MGPU.mark("other")
            if iteration < opt.iterations:
                    appearance_gaussian.optimizer.step()
                    appearance_gaussian.optimizer.zero_grad(set_to_none = True)
                    MGPU.mark("adam")
'''


def patch_source(source):
    """Return training_appearance's source with the two blocks replaced."""
    assert source.count(BEGIN) == 1 and source.count(END) == 1, "training_appearance changed; check the markers"
    head, rest = source.split(BEGIN, 1)
    old_block, tail = rest.split(END, 1)
    for line in ("viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))", "pipe.debug = True",
                 "Ll1 = l1_loss(image_canonical, gt_image)",
                 "appearace_graph.compute_loss(appearance_gaussian, lossp, is_start_frame)", "loss.backward()"):
        assert old_block.count(line) == 1, f"unexpected source in the replaced block: {line}"
    assert "optimizer" not in old_block
    source = head + NEW_BLOCK + tail
    assert source.count(STEP_BEGIN + STEP_END) == 1, "training_appearance changed; check the optimizer step"
    return source.replace(STEP_BEGIN + STEP_END, NEW_STEP)


class Worker:
    """What the patched training loop calls (as MGPU) on one rank."""

    def __init__(self, args, rank):
        import torch
        import torch.distributed as dist
        from experiments.mgpu.dp import sync_time

        self.torch, self.dist, self.sync_time = torch, dist, sync_time
        self.rank, self.ranks, self.reg, self.profile = rank, args.ranks, args.reg, args.profile
        self.camera_log = open(args.out / f"cameras.rank{rank}.jsonl", "a") if args.log_cameras else None
        self.reset(None)

    def reset(self, frame):
        self.frame, self.iteration, self.optimizer, self.buffer = frame, 0, None, None
        self.totals = dict.fromkeys(SEGMENTS, 0.0)
        self.steps = 0  # profiled steps
        self.stamp = self.loop_start = None
        self.load_s = 0.0
        self.start_diff = 0.0
        self.grad_buffer_bytes = 0

    def begin(self, iteration):
        self.iteration = iteration
        if iteration == 1:
            self.dist.barrier()  # ranks finish loading at different times; do not count that as step time
            self.stamp = self.loop_start = self.sync_time()
        if iteration > PROFILE_SKIP:
            self.steps += 1

    def pick(self, stack, all_cameras, randint):
        picked, stack = pick_cameras(stack, all_cameras, self.ranks, randint)
        if self.camera_log:
            self.camera_log.write(json.dumps(dict(frame=self.frame, step=self.iteration,
                                                  cameras=[c.image_name for c in picked])) + "\n")
        return picked, stack

    def mark(self, segment):
        if not self.profile:
            return
        now = self.sync_time()
        if self.iteration > PROFILE_SKIP:
            self.totals[segment] += now - self.stamp
        self.stamp = now

    def total_loss(self, image_loss, graph, gaussians, lossp, is_start_frame):
        """This rank's share of the step loss; summed over ranks it is mean image loss + regulariser."""
        if self.reg == "shard":
            share, info = regularizer_shard(graph, gaussians, lossp, self.rank, self.ranks)
            return image_loss / self.ranks + share, info
        full, info = graph.compute_loss(gaussians, lossp, is_start_frame)
        return (image_loss + full) / self.ranks, info

    def params(self, gaussians):
        return [p for group in gaussians.optimizer.param_groups for p in group["params"]]

    def sync_gradients(self, gaussians):
        from experiments.mgpu.dp import check_replicas

        if self.optimizer is not gaussians.optimizer:  # first step of a frame: new Gaussians
            self.optimizer = gaussians.optimizer
            self.buffer = AllGradients(self.params(gaussians), self.torch)
            self.grad_buffer_bytes = self.buffer.flat.nbytes
            self.start_diff = check_replicas(self.buffer.params, self.rank, self.ranks, self.frame, 0)
            if self.profile:
                self.stamp = self.sync_time()
        self.buffer.pack()
        self.mark("pack")
        self.dist.all_reduce(self.buffer.flat, op=self.dist.ReduceOp.SUM)
        self.mark("allreduce")
        self.buffer.unpack()
        self.mark("unpack")

    def segments_ms(self):
        """Milliseconds per profiled step (the last step of a frame has no optimizer step)."""
        return [1e3 * self.totals[s] / max(1, self.steps) for s in SEGMENTS]


class AllGradients:
    """One flat buffer for the gradients of every optimized tensor (as dp.py's GradientBuffer, but it
    keeps groups whatever their learning rate: TaoGS changes learning rates during a frame)."""

    def __init__(self, params, torch):
        self.params = params
        sizes = [p.numel() for p in params]
        self.flat = params[0].new_empty(sum(sizes))
        self.chunks = self.flat.split(sizes)

    def pack(self):
        for param, chunk in zip(self.params, self.chunks):
            if param.grad is None:
                chunk.zero_()
            else:
                chunk.copy_(param.grad.reshape(-1))

    def unpack(self):
        for param, chunk in zip(self.params, self.chunks):
            param.grad = chunk.view_as(param)  # consumed by the optimizer before the next pack


# ---- GPU assignment -----------------------------------------------------------------------------------------
def visible_order(visible, devices, rank):
    """CUDA_VISIBLE_DEVICES of `rank`: its own GPU first (so it is cuda:0), then every other GPU used."""
    names = visible.split(",") if visible else None
    ids = [names[d] if names else str(d) for d in devices]
    return ",".join(dict.fromkeys([ids[rank], *ids]))


def gpu_identity(torch):
    """Physical identity of this process's cuda:0: UUID and, where the driver gives it, the PCI bus id."""
    bus = None
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        device, text = ctypes.c_int(), ctypes.create_string_buffer(32)
        if (driver.cuDeviceGet(ctypes.byref(device), 0) == 0
                and driver.cuDeviceGetPCIBusId(text, len(text), device) == 0):
            bus = text.value.decode().lower()
    except (OSError, AttributeError):
        pass
    return dict(uuid=str(torch.cuda.get_device_properties(0).uuid), pci_bus_id=bus)


def duplicate_gpus(identities):
    """Groups of ranks on one physical GPU. Compared by PCI bus id (what NCCL compares) when every rank
    has one, else by UUID."""
    key = "pci_bus_id" if all(item["pci_bus_id"] for item in identities) else "uuid"
    ranks = {}
    for rank, item in enumerate(identities):
        ranks.setdefault(item[key], []).append(rank)
    return [group for group in ranks.values() if len(group) > 1]


def check_distinct_gpus(store, rank, ranks, identity, backend, visible):
    """Exchange GPU identities through the store, before any process group exists.

    NCCL needs one GPU per rank, so a shared GPU is an error there; gloo allows it (local tests).
    """
    own = dict(identity, visible=visible)
    print(f"MGPU_GPU rank {rank}: cuda:0 uuid={own['uuid']} pci={own['pci_bus_id']} "
          f"CUDA_VISIBLE_DEVICES={visible}", flush=True)
    store.set(f"gpu/{rank}", json.dumps(own))
    everyone = [json.loads(store.get(f"gpu/{r}")) for r in range(ranks)]  # waits for every rank
    shared = duplicate_gpus(everyone)
    table = "; ".join(f"rank {r}: uuid={g['uuid']} pci={g['pci_bus_id']} visible={g['visible']}"
                      for r, g in enumerate(everyone))
    print(f"MGPU_GPU rank {rank} sees all ranks: {table}; shared GPUs: {shared or 'none'}", flush=True)
    # the others must have read every entry before a failing rank may bring the job down
    store.set(f"gpu_checked/{rank}", "1")
    for other in range(ranks):
        store.get(f"gpu_checked/{other}")
    if shared and backend == "nccl":
        raise RuntimeError(f"MGPU_GPU ERROR: ranks {shared} share a physical GPU, which NCCL does not allow "
                           f"(use one --devices entry per GPU, or --backend gloo). {table}")


# ---- one rank -----------------------------------------------------------------------------------------------
def train_rank(args, rank, private_root):
    base, prepared, out = args.base, args.prepared, args.out
    N, P, K = args.n, args.ranks, args.frames
    taogs = taogs_root()
    sys.dont_write_bytecode = True  # nothing may be written into the pinned copy
    os.chdir(taogs)
    sys.path.insert(0, str(taogs))
    sys.path.append(str(REPO))
    import torch
    import torch.distributed as dist
    import train  # the pinned train.py; importing it runs no training
    from experiments.mgpu.dp import check_replicas, gather, sync_time, write_result

    # Reuse train.py's own argument parsing and global setup: its main block up to the stage loops.
    main_src = (taogs / "train.py").read_text().split('if __name__ == "__main__":\n', 1)[1]
    setup_src = textwrap.dedent(main_src.split('    if args.stage in ("all", "motion"):', 1)[0])
    sys.argv = ["train.py", "-s", str(prepared / "train_src"), "-m", str(out), "--flow_path",
                str(prepared / "visibility.npz"), "--stage", "appearance", "--motion_folder",
                str(base / "motion" / "track"), "--skip_frame", "0", "--frame_st", "0", "--frame_ed", str(K),
                "--appearance_rest_iters", str(N), "--parallel_load"]
    exec(compile(setup_src, str(taogs / "train.py") + ":main-setup", "exec"), train.__dict__)
    targs = train.args
    app_root = Path(targs.run_root) / "appearance"  # rank 0's checkpoints; every rank reads them
    # Rebuilding a frame writes its start state (cpc/) and logging files: each rank > 0 uses its own folder.
    own_root = app_root if rank == 0 else private_root / f"rank{rank}" / "appearance"
    own_root.mkdir(parents=True, exist_ok=True)
    targs.model_path = str(own_root)
    train.warpDQB = train.S2NRaySamples()
    train.motion_graph = train.node_graph()
    train.appearace_graph = train.node_graph()
    loss_params = train.LossParamsS2()

    worker = Worker(args, rank)
    train.MGPU = worker
    original = inspect.getsource(train.training_appearance)
    patched = patch_source(original)
    if rank == 0:
        (out / "training_appearance.diff").write_text("".join(difflib.unified_diff(
            original.splitlines(True), patched.splitlines(True),
            "train.py:training_appearance", "mgpu_appearance.py:training_appearance")))
    exec(compile(patched, str(taogs / "train.py") + ":mgpu", "exec"), train.__dict__)

    scene_class = train.Scene

    def timed_scene(*p, **k):
        started = time.perf_counter()
        scene = scene_class(*p, **k)
        worker.load_s += time.perf_counter() - started
        return scene

    train.Scene = timed_scene
    save_ply = train.GaussianModel.save_ply
    finished = {}

    def atomic_save_ply(self, path):
        is_checkpoint = Path(path).parent.name == "ckt"
        if is_checkpoint:  # end of a frame's training
            finished["loop_seconds"] = sync_time() - worker.loop_start
            params = [p.detach() for p in worker.params(self)]
            finished["diff"] = check_replicas(params, rank, P, worker.frame, N)
            finished["gaussians"] = params[0].shape[0]
            if rank != 0:
                return
        tmp = str(path) + ".tmp"
        save_ply(self, tmp)
        os.replace(tmp, path)

    train.GaussianModel.save_ply = atomic_save_ply

    def final(t):
        return app_root / "ckt" / f"point_cloud_{t}.ply"

    def call(frame_idx, propagate):
        train.training_appearance(train.lp.extract(targs), train.op.extract(targs), train.pp.extract(targs),
                                  loss_params, targs.test_iterations, targs.debug_from, False, frame_idx,
                                  args=targs, propagate_to_next=propagate)

    gpu_name = torch.cuda.get_device_name(0)
    config = dict(ranks=P, steps=N, reg=args.reg, backend=args.backend, devices=args.devices,
                  profile=args.profile, profile_skip_steps=PROFILE_SKIP, torch=torch.__version__, gpu_name=gpu_name)
    result_path = out / "result.json"
    for t in args.todo:
        dist.barrier()  # rank 0 has written frame t-1's checkpoint
        assert final(t - 1).exists(), f"frame {t}: missing checkpoint of frame {t - 1}"
        worker.reset(t)
        finished.clear()
        torch.cuda.reset_peak_memory_stats()
        t0 = sync_time()
        # A: rebuild frame t's starting state from frame t-1's final state (TaoGS's --skip_frame path)
        targs.skip_frame, targs.cpc_path = t - 1, str(app_root)
        call(t - 1, True)
        # B: train frame t for N steps of P cameras
        t1 = sync_time()
        worker.load_s = 0.0
        targs.cpc_path = str(own_root)
        start_state = own_root / "cpc" / f"point_cloud_{t}.ply"
        # Scene silently creates Gaussians from scratch if this file cannot be loaded
        assert start_state.exists(), f"frame {t}: the rebuild did not write {start_state}"
        call(t, False)
        t2 = sync_time()
        assert "loop_seconds" in finished, f"frame {t}: no final checkpoint"
        if rank != 0:
            shutil.rmtree(own_root / "cpc", ignore_errors=True)
        mine = [t2 - t0, t1 - t0, t2 - t1, worker.load_s, finished["loop_seconds"],
                torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20,
                *worker.segments_ms()]
        rows = gather(torch.tensor(mine, dtype=torch.float64, device="cuda"), P).cpu()
        if rank != 0:
            continue
        assert final(t).exists(), f"frame {t}: no final checkpoint"
        worst = rows.amax(dim=0).tolist()
        record = dict(frame=t, n=N, b=P, ranks=P, reg=args.reg,
                      seconds=worst[0], rebuild_seconds=worst[1], train_seconds=worst[2], load_s=worst[3],
                      loop_seconds=worst[4], ms_per_step=1e3 * worst[4] / N,
                      peak_alloc_mib=worst[5], peak_reserved_mib=worst[6],
                      peak_alloc_mib_per_rank=rows[:, 5].tolist(),
                      peak_reserved_mib_per_rank=rows[:, 6].tolist(),
                      gaussians=finished["gaussians"], grad_buffer_bytes=worker.grad_buffer_bytes,
                      replica_start_diff=worker.start_diff, replica_max_diff=max(worker.start_diff, finished["diff"]))
        if args.profile:
            record["segments_ms"] = {"per_rank": [dict(zip(SEGMENTS, row)) for row in rows[:, 7:].tolist()],
                                     "max": dict(zip(SEGMENTS, worst[7:]))}
        with open(out / "timing.jsonl", "a") as stream:
            stream.write(json.dumps(record) + "\n")
        old = json.loads(result_path.read_text())["per_frame"] if result_path.exists() else []
        write_result(result_path, build_result(config, merge_frames(old, [record]), K))
        print(f"CHECK_REPLICAS frame {t}: ranks={P} start_diff={worker.start_diff:.6g} "
              f"end_diff={finished['diff']:.6g} OK", flush=True)
        print(f"MGPU frame {t} done in {record['seconds']:.0f}s (N={N}, P={P}, reg={args.reg}, "
              f"load {record['load_s']:.1f}s, {record['ms_per_step']:.2f} ms/step)", flush=True)


def run_rank(rank, args, private_root):
    # TaoGS hard-codes cuda:0 and loads cameras from new threads (which start on device 0), so this
    # rank's GPU is made device 0. The other GPUs stay visible (needed for NCCL peer-to-peer). Because
    # the order differs per rank, NCCL must be told the device (device_id below): left to guess, torch
    # takes cuda:<rank>, which in these orders is another rank's GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_order(os.environ.get("CUDA_VISIBLE_DEVICES"), args.devices, rank)
    if rank != 0:
        log = open(args.out / f"rank{rank}.log", "a", buffering=1)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    import torch
    import torch.distributed as dist

    try:
        store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]))
        torch.cuda.set_device(0)
        check_distinct_gpus(store, rank, args.ranks, gpu_identity(torch), args.backend,
                            os.environ["CUDA_VISIBLE_DEVICES"])
        dist.init_process_group(args.backend, store=store, rank=rank, world_size=args.ranks,
                                device_id=torch.device("cuda", 0))
        train_rank(args, rank, private_root)
        dist.destroy_process_group()
    except (KeyboardInterrupt, SystemExit) as error:
        raise RuntimeError(f"Rank {rank} exited before training completed") from error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranks", type=int, required=True, help="processes = cameras per step")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--n", type=int, required=True, help="appearance steps per frame")
    parser.add_argument("--reg", choices=("replicate", "shard"), default="replicate")
    parser.add_argument("--backend", choices=("auto", "nccl", "gloo"), default="auto")
    parser.add_argument("--devices", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--log-cameras", action="store_true", help="record every step's cameras")
    args = parser.parse_args(argv)
    if min(args.ranks, args.n, args.frames) < 1:
        parser.error("--ranks, --n and --frames must be positive")
    if args.devices is None:
        args.devices = list(range(args.ranks))
    if len(args.devices) != args.ranks or min(args.devices) < 0:
        parser.error("--devices must supply one nonnegative CUDA device index per rank")
    if args.backend == "auto":
        args.backend = "nccl" if len(set(args.devices)) == args.ranks else "gloo"
    args.base, args.prepared, args.out = args.base.resolve(), args.prepared.resolve(), args.out.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    sys.path.append(str(REPO))
    import torch.multiprocessing as mp
    from experiments.mgpu.dp import open_rendezvous

    first = args.base / "appearance" / "ckt" / "point_cloud_0.ply"
    for path in (first, args.base / "motion" / "track" / "ckt", args.prepared / "train_src" / "transforms.json",
                 taogs_root() / "train.py"):
        if not path.exists():
            raise SystemExit(f"missing input: {path}")
    checkpoints = args.out / "appearance" / "ckt"
    checkpoints.mkdir(parents=True, exist_ok=True)
    result = args.out / "result.json"
    if result.exists():
        old = json.loads(result.read_text())["config"]
        changed = [k for k in ("ranks", "steps", "reg") if old[k] != getattr(args, "n" if k == "steps" else k)]
        if changed:
            raise SystemExit(f"{args.out} holds a run with different {changed}; use another --out")
    if not (checkpoints / "point_cloud_0.ply").exists():
        tmp = checkpoints / "point_cloud_0.copy.tmp"
        shutil.copyfile(first, tmp)
        os.replace(tmp, checkpoints / "point_cloud_0.ply")
    # decided once here, so that every rank skips the same frames
    args.todo = [t for t in range(1, args.frames) if not (checkpoints / f"point_cloud_{t}.ply").exists()]
    if args.todo:
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        store = open_rendezvous()
        try:
            os.environ["MASTER_ADDR"] = MASTER_ADDR
            os.environ["MASTER_PORT"] = str(store.port)
            with tempfile.TemporaryDirectory(prefix="taogs-mgpu-") as private_root:
                mp.spawn(run_rank, args=(args, Path(private_root)), nprocs=args.ranks, join=True)
        finally:
            del store
    print("MGPU_DONE", flush=True)


if __name__ == "__main__":
    main()
