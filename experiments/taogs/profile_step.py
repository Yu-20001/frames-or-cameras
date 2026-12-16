#!/usr/bin/env python3
"""E19: where does one TaoGS training step (frames after the first) spend its time?

Frame t is resumed from a finished sequential run (--base) through TaoGS's existing --skip_frame path,
trained for --steps steps of its normal schedule, and stopped. Steps 1..20 are warm-up. Three runs,
each in its own process from the same starting state and seed:
  plain      the unmodified loop, one synchronize at each end of the timed window
  segmented  the same loop with synchronize before and after render, image loss, regulariser forward,
             backward and optimizer ("other" is the rest of the step)
  noreg      compute_loss replaced by zero (regulariser forward + backward = plain - noreg)

No TaoGS file is modified. train.py is imported from the pinned copy, its own argument setup is reused,
and functions are wrapped at run time. GaussianModel.update_learning_rate (called at the top of every
step with the step number) marks the step boundaries. Everything TaoGS writes goes to scratch/.
usage: profile_step.py --stage appearance|motion --base RUNS/base --prepared DATA/prepared --frame 5 --steps 300 --out X.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).absolute().parents[2]              # worktree root
TAOGS = HERE / "third_party" / "TaoGS"
MODES = ("plain", "segmented", "noreg")
SEGMENTS = ("render", "image_loss", "reg_fwd", "backward", "optimizer")
WARMUP = 20
MOTION_TOPO_ITER = 3000                                  # MotionOptimizationParams.topo_densify_from_iter

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["appearance", "motion"], required=True)
ap.add_argument("--base", type=Path, required=True)
ap.add_argument("--prepared", type=Path, required=True)
ap.add_argument("--frame", type=int, default=5)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)     # internal: one measurement process
a = ap.parse_args()
base, prepared, out = a.base.resolve(), a.prepared.resolve(), a.out.resolve()
T, N = a.frame, a.steps
assert T >= 1, "--frame must be >= 1"
assert N > WARMUP, f"--steps must be > {WARMUP}"
assert a.stage == "appearance" or N < MOTION_TOPO_ITER, "motion window must end before candidate insertion (step 3000)"
assert base not in out.parents, "--out must not be inside --base"
work = ROOT / "scratch" / "taogs_profile" / f"{a.stage}_f{T}"


def parent():
    work.mkdir(parents=True, exist_ok=True)
    runs = {}
    for mode in MODES:
        log, part = work / f"{mode}.log", work / f"{mode}.json"
        part.unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", a.stage, "--base", str(base),
               "--prepared", str(prepared), "--frame", str(T), "--steps", str(N), "--out", str(out), "--mode", mode]
        t0 = time.time()
        with log.open("w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")).returncode
        if rc != 0 or not part.exists():
            print("".join(log.read_text(errors="replace").splitlines(True)[-40:]))
            sys.exit(f"PROFILE_FAILED {mode} (exit {rc}), log: {log}")
        runs[mode] = json.loads(part.read_text())
        print(f"{mode}: {runs[mode]['ms_per_step']:.2f} ms/step, loss at step {N} = "
              f"{runs[mode]['loss_last']:.7f} ({time.time() - t0:.0f}s)", flush=True)

    p, s, z = (runs[m] for m in MODES)
    for k in ("gaussians", "cameras", "resolution"):
        assert p[k] == s[k] == z[k], f"{k} differs between runs"
    procs = max((r["other_gpu_proc_list"] for r in runs.values()), key=len)
    res = dict(
        stage=a.stage, frame=T, steps=N, timed_steps=N - WARMUP,
        gaussians=p["gaussians"], cameras=p["cameras"], resolution=p["resolution"],
        plain_ms_per_step=p["ms_per_step"], noreg_ms_per_step=z["ms_per_step"],
        reg_share=1 - z["ms_per_step"] / p["ms_per_step"],
        segmented_ms=s["segmented_ms"], segmented_total_ms=s["ms_per_step"],
        gpu=p["gpu"], gpu_mem_peak_mib=p["gpu_mem_peak_mib"],
        gpu_mem_reserved_peak_mib=max(r["gpu_mem_reserved_peak_mib"] for r in runs.values()),
        other_gpu_procs=len(procs), other_gpu_proc_list=procs,
        loss_at_last_step={m: runs[m]["loss_last"] for m in MODES},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[{a.stage} frame {T}] {res['gaussians']} gaussians, {res['cameras']} cameras, {res['resolution']}")
    print(f"plain {res['plain_ms_per_step']:.2f} ms/step, noreg {res['noreg_ms_per_step']:.2f} ms/step, "
          f"reg_share {res['reg_share'] * 100:.1f}%")
    for k, v in res["segmented_ms"].items():
        print(f"  {k:12s} {v:7.3f} ms  {v / res['segmented_total_ms'] * 100:5.1f}%")
    print(f"  {'total':12s} {res['segmented_total_ms']:7.3f} ms")
    print(f"other GPU processes: {len(procs)}")
    print("PROFILE_DONE")


def other_gpu_procs():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout
    found = []
    for line in q.splitlines():
        pid, mib, name = (x.strip() for x in line.split(",", 2))
        if int(pid) != os.getpid():
            found.append(dict(name=os.path.basename(name.split()[0]), used_mib=mib))
    return found


def child():
    sys.dont_write_bytecode = True
    run_root = work / a.mode
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True)

    os.chdir(TAOGS)
    sys.path.insert(0, str(TAOGS))
    import torch  # noqa: F401  (must be loaded before TaoGS's compiled extensions)
    import train  # the pinned train.py; importing it runs no training

    # Reuse train.py's own argument parsing and global setup: the part of its main block before the stage loops.
    main_src = (TAOGS / "train.py").read_text().split('if __name__ == "__main__":\n', 1)[1]
    setup_src = textwrap.dedent(main_src.split('    if args.stage in ("all", "motion"):', 1)[0])
    frames = len(list((base / "appearance" / "ckt").glob("point_cloud_[0-9]*.ply")))
    assert T < frames, f"--frame {T} outside the base run ({frames} frames)"
    motion_folder = base / "motion" / "track"
    sys.argv = ["train.py", "-s", str(prepared / "train_src"), "-m", str(run_root), "--flow_path",
                str(prepared / "visibility.npz"), "--stage", a.stage, "--skip_frame", str(T - 1),
                "--frame_st", "0", "--frame_ed", str(frames), "--parallel_load"]
    if a.stage == "appearance":
        sys.argv += ["--motion_folder", str(motion_folder)]
    else:
        sys.argv += ["--load_graph"]
    exec(compile(setup_src, str(TAOGS / "train.py") + ":main-setup", "exec"), train.__dict__)
    args = train.args

    # ---- rebuild frame t's starting state from frame t-1 (TaoGS's --skip_frame path)
    if a.stage == "appearance":
        args.model_path = str(run_root / "appearance")
        train.warpDQB = train.S2NRaySamples()
        train.motion_graph = train.node_graph()
        train.appearace_graph = train.node_graph()
        loss_params = train.LossParamsS2()
        reg_owner = train.appearace_graph

        def call(frame_idx, propagate):
            train.training_appearance(train.lp.extract(args), train.op.extract(args), train.pp.extract(args),
                                      loss_params, args.test_iterations, args.debug_from, False, frame_idx,
                                      args=args, propagate_to_next=propagate)

        args.cpc_path = str(base / "appearance")           # read only: loads ckt/point_cloud_<t-1>.ply
        call(T - 1, True)
        args.cpc_path = args.model_path
    else:
        # The skip path reads and writes under model_path, so give it copies of the base run's files.
        args.model_path = str(run_root / "motion" / "track")
        for rel in (f"ckt/point_cloud_{T - 1}.ply", f"cpc/point_cloud_{T}.ply", f"graph_{T - 1}.obj"):
            dst = Path(args.model_path) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(motion_folder / rel, dst)
        (Path(args.model_path) / "ckt_prune").mkdir(exist_ok=True)
        motion_loss = train.loss_motion.extract(args)
        reg_owner = train.dynamicGS_term

        def call(frame_idx, propagate):
            # tp (RoMa topology handler) is only used for the first frame and from step 3000 on.
            train.training_motion(train.lp.extract(args), train.MotionOptimizationParams(args.iterations),
                                  train.pp.extract(args), motion_loss, args.test_iterations, args.save_iterations,
                                  args.debug_from, False, None, frame_idx, ply_path=args.ply_path, args=args)

        call(T - 1, False)

    # ---- instrumentation, installed only for frame t
    info = {}
    acc = dict.fromkeys(SEGMENTS, 0.0)
    timing = {"on": False}

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    def timed(name, fn):
        def wrapper(*p, **k):
            if not timing["on"]:
                return fn(*p, **k)
            t0 = sync()
            r = fn(*p, **k)
            acc[name] += sync() - t0
            return r
        return wrapper

    class StopProfile(Exception):
        pass

    orig_update_lr = train.GaussianModel.update_learning_rate

    def update_lr(self, iteration, *p, **k):
        if iteration == 1 and a.mode == "segmented":
            self.optimizer.step = timed("optimizer", self.optimizer.step)
            self.optimizer.zero_grad = timed("optimizer", self.optimizer.zero_grad)
        if iteration == WARMUP + 1:
            info["procs_before"] = other_gpu_procs()
            timing["on"] = True
            info["t0"] = sync()
        elif iteration == N + 1:
            info["t1"] = sync()
            timing["on"] = False
            info["procs_after"] = other_gpu_procs()
            raise StopProfile
        return orig_update_lr(self, iteration, *p, **k)

    orig_report = train.training_report

    def report(tb_writer, gaussian, iteration, Ll1, loss, *p, **k):
        if iteration == N:
            info.update(loss_last=loss.item(), gaussians=gaussian.get_xyz.shape[0])
        return orig_report(tb_writer, gaussian, iteration, Ll1, loss, *p, **k)

    orig_scene = train.Scene

    class RecordingScene(orig_scene):
        def __init__(self, *p, **k):
            super().__init__(*p, **k)
            cams = self.getTrainCameras()
            sizes = sorted({(c.image_width, c.image_height) for c in cams})
            info.update(cameras=len(cams), resolution=", ".join(f"{w}x{h}" for w, h in sizes))

    train.GaussianModel.update_learning_rate = update_lr
    train.training_report = report
    train.Scene = RecordingScene
    if a.mode == "segmented":
        train.render_taming = timed("render", train.render_taming)
        train.l1_loss = timed("image_loss", train.l1_loss)
        train.fast_ssim = timed("image_loss", train.fast_ssim)
        reg_owner.compute_loss = timed("reg_fwd", reg_owner.compute_loss)
        torch.Tensor.backward = timed("backward", torch.Tensor.backward)
    elif a.mode == "noreg":
        zero = torch.zeros((), device="cuda")
        reg_owner.compute_loss = lambda *p, **k: (zero, {})

    torch.cuda.reset_peak_memory_stats()
    try:
        call(T, False)
        sys.exit(f"frame {T} finished before step {N + 1}: --steps too large")
    except StopProfile:
        pass

    ms = (info["t1"] - info["t0"]) / (N - WARMUP) * 1e3
    res = dict(ms_per_step=ms, loss_last=info["loss_last"], gaussians=info["gaussians"], cameras=info["cameras"],
               resolution=info["resolution"], gpu=torch.cuda.get_device_name(0),
               gpu_mem_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
               gpu_mem_reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
               other_gpu_proc_list=max(info["procs_before"], info["procs_after"], key=len))
    if a.mode == "segmented":
        seg = {k: v / (N - WARMUP) * 1e3 for k, v in acc.items()}
        assert all(v > 0 for v in seg.values()), f"a wrapped segment was never called: {seg}"
        seg["other"] = ms - sum(seg.values())
        res["segmented_ms"] = seg
    (work / f"{a.mode}.json").write_text(json.dumps(res))
    print("CHILD_DONE", flush=True)


child() if a.mode else parent()
