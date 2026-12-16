#!/usr/bin/env python3
"""Emulate camera-split (multi-GPU) appearance training of TaoGS on one GPU.

Every appearance step draws B different training cameras, averages the image loss over them, adds the
camera-independent regulariser (appearace_graph.compute_loss) once, and does one backward and one
optimizer step. This is the meaning of b<B>n<N> in experiments/g0/g0.py, with N = steps per frame.
Frame t starts from the finished state of frame t-1 (sequential); frame 0 and all motion results come
from an existing sequential run (--base). B == 1 is the original single-camera training.

No TaoGS file is modified. train.py is imported from the pinned copy and set up as in wf_appearance.py.
The only difference in training is that one block of train.training_appearance (camera pick up to
"loss = loss + reg_loss") is replaced in its source text, which is then exec'd in train's namespace.
GaussianModel.save_ply is also wrapped to write atomically, so a killed run never leaves a partial
checkpoint that a restart would treat as finished.

Output layout (same as a TaoGS run, so eval_taogs.py works):
  OUT/appearance/ckt/point_cloud_<t>.ply   final state of frame t
  OUT/timing.jsonl                         one line per trained frame: frame, n, b, seconds, peak memory
  OUT/training_appearance.diff             the source change that was exec'd
usage: cam_appearance.py --base RUNS/base --prepared DATA/prepared --out RUNS/camB8N1250 --frames 30 --n 1250 --b 8
Interrupted runs continue from the last finished frame.
"""
import argparse
import difflib
import inspect
import json
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path

TAOGS = Path(os.environ.get("TAOGS_ROOT") or Path(__file__).resolve().parent / "third_party" / "TaoGS").resolve()

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=Path, required=True)
ap.add_argument("--prepared", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--frames", type=int, required=True)
ap.add_argument("--n", type=int, required=True, help="appearance steps per frame")
ap.add_argument("--b", type=int, required=True, help="different training cameras per step")
a = ap.parse_args()
base, prepared, out = a.base.resolve(), a.prepared.resolve(), a.out.resolve()
N, B, K = a.n, a.b, a.frames
assert N > 0 and B > 0 and K > 0

sys.dont_write_bytecode = True                      # nothing may be written into the pinned copy
os.chdir(TAOGS)
sys.path.insert(0, str(TAOGS))
import torch  # noqa: F401  (must be loaded before TaoGS's compiled extensions)
import train  # the pinned train.py; importing it runs no training

# Reuse train.py's own argument parsing and global setup: the part of its main block before the stage loops.
main_src = (TAOGS / "train.py").read_text().split('if __name__ == "__main__":\n', 1)[1]
setup_src = textwrap.dedent(main_src.split('    if args.stage in ("all", "motion"):', 1)[0])
sys.argv = ["train.py", "-s", str(prepared / "train_src"), "-m", str(out), "--flow_path", str(prepared / "visibility.npz"),
            "--stage", "appearance", "--motion_folder", str(base / "motion" / "track"), "--skip_frame", "0",
            "--frame_st", "0", "--frame_ed", str(K), "--appearance_rest_iters", str(N), "--parallel_load"]
exec(compile(setup_src, str(TAOGS / "train.py") + ":main-setup", "exec"), train.__dict__)
args = train.args
app_root = Path(args.run_root) / "appearance"
(app_root / "ckt").mkdir(parents=True, exist_ok=True)
args.model_path = str(app_root)
train.warpDQB = train.S2NRaySamples()
train.motion_graph = train.node_graph()
train.appearace_graph = train.node_graph()
loss_params = train.LossParamsS2()

# ---- the one training change: B cameras per step ------------------------------------------------------------
BEGIN = "        # Pick a random Camera\n"
END = "        loss = loss + reg_loss"
NEW_BLOCK = '''\
        # Pick CAM_B different cameras; the image loss of this step is their mean (g0.py's b<B>)
        assert not is_start_frame, "densification statistics are per camera; only later frames are supported"
        picked, cam_losses, cam_l1 = [], [], []
        if (iteration - 1) == debug_from:
            pipe.debug = True
        for _ in range(CAM_B):
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
                assert CAM_B <= len(viewpoint_stack), "more cameras per step than training cameras"
            # without replacement as before; after a refill, skip the cameras this step already has
            free = [i for i, c in enumerate(viewpoint_stack) if all(c is not p for p in picked)]
            viewpoint_cam = viewpoint_stack.pop(free[randint(0, len(free)-1)])
            picked.append(viewpoint_cam)
            # Render
            render_canonical = render_taming(viewpoint_cam, appearance_gaussian, pipe, background)
            image_canonical , viewspace_point_tensor, visibility_filter, radii = render_canonical["render"], render_canonical["viewspace_points"], render_canonical["visibility_filter"], render_canonical["radii"]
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
            cam_losses.append(loss)
            cam_l1.append(Ll1)
        loss = sum(cam_losses) / CAM_B
        Ll1 = sum(cam_l1) / CAM_B

        loss_info = {}
        loss_info["rgb_loss"] = loss.item()
        reg_loss, reg_loss_info = appearace_graph.compute_loss(appearance_gaussian, lossp, is_start_frame)
        loss_info.update(reg_loss_info)
        loss = loss + reg_loss'''

orig_src = inspect.getsource(train.training_appearance)
assert orig_src.count(BEGIN) == 1 and orig_src.count(END) == 1, "training_appearance changed; check the markers"
head, rest = orig_src.split(BEGIN, 1)
old_block, tail = rest.split(END, 1)
# the replaced text must be exactly the single-camera step this driver was written against
for line in ("viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))", "pipe.debug = True",
             "Ll1 = l1_loss(image_canonical, gt_image)", "appearace_graph.compute_loss(appearance_gaussian, lossp, is_start_frame)"):
    assert old_block.count(line) == 1, f"unexpected source in the replaced block: {line}"
assert "backward" not in old_block and "optimizer" not in old_block
new_src = head + NEW_BLOCK + tail
diff = "".join(difflib.unified_diff(orig_src.splitlines(True), new_src.splitlines(True),
                                    "train.py:training_appearance", "cam_appearance.py:training_appearance"))
(out / "training_appearance.diff").write_text(diff)
train.CAM_B = B
exec(compile(new_src, str(TAOGS / "train.py") + ":cam-batch", "exec"), train.__dict__)

_orig_save_ply = train.GaussianModel.save_ply


def _atomic_save_ply(self, path):
    tmp = str(path) + ".tmp"
    _orig_save_ply(self, tmp)
    os.replace(tmp, path)


train.GaussianModel.save_ply = _atomic_save_ply


def final(t):
    return app_root / "ckt" / f"point_cloud_{t}.ply"


def call(frame_idx, propagate):
    train.training_appearance(train.lp.extract(args), train.op.extract(args), train.pp.extract(args), loss_params,
                              args.test_iterations, args.debug_from, False, frame_idx, args=args,
                              propagate_to_next=propagate)


if not final(0).exists():
    tmp0 = final(0).with_suffix(".copy.tmp")
    shutil.copyfile(base / "appearance" / "ckt" / "point_cloud_0.ply", tmp0)
    os.replace(tmp0, final(0))

args.cpc_path = str(app_root)
for t in range(1, K):
    if final(t).exists():
        continue
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    # A: rebuild frame t's starting state from frame t-1's final state (TaoGS's --skip_frame path)
    args.skip_frame = t - 1
    call(t - 1, True)
    # B: train frame t for N steps of B cameras
    t1 = time.time()
    call(t, False)
    torch.cuda.synchronize()
    t2 = time.time()
    assert final(t).exists(), f"frame {t}: no final checkpoint"
    rec = dict(frame=t, n=N, b=B, seconds=t2 - t0, rebuild_seconds=t1 - t0, train_seconds=t2 - t1,
               peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    with open(out / "timing.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"CAM frame {t} done in {rec['seconds']:.0f}s (N={N}, B={B})", flush=True)
print("CAM_DONE", flush=True)
