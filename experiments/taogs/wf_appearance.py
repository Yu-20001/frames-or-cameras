#!/usr/bin/env python3
"""Emulate the appearance-stage wavefront of TaoGS on one GPU.

Frame t starts from frame t-1's appearance state after L of its N steps (frame 0: its final state)
and then trains all N steps itself. Motion results and the frame-0 appearance come from an existing
sequential run (--base). L == N is plain sequential training and is used to validate this driver
against run_qcurve.sh's app<N> runs.

No TaoGS file is modified. train.py is imported from the pinned copy and its own argument setup is
reused; GaussianModel.update_learning_rate (called at the top of every step with the step number)
is wrapped so that the state is saved when step L has been applied. Starting a frame from a saved
state uses TaoGS's existing --skip_frame path.

Output layout (same as a TaoGS run, so eval_taogs.py works):
  OUT/appearance/ckt/point_cloud_<t>.ply   final state of frame t
  OUT/handoff/ckt/point_cloud_<t>.ply      state of frame t after L steps (what frame t+1 starts from)
usage: wf_appearance.py --base RUNS/base --prepared DATA/prepared --out RUNS/wfN10000L5000 --frames 30 --n 10000 --l 5000
Interrupted runs continue from the last finished frame.
"""
import argparse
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
ap.add_argument("--n", type=int, default=10000, help="appearance steps per frame")
ap.add_argument("--l", type=int, required=True, help="hand the state to the next frame after this many steps")
a = ap.parse_args()
base, prepared, out = a.base.resolve(), a.prepared.resolve(), a.out.resolve()
N, L, K = a.n, a.l, a.frames
assert 0 < L <= N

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
hand_root = Path(args.run_root) / "handoff"
for d in (app_root / "ckt", hand_root / "ckt"):
    d.mkdir(parents=True, exist_ok=True)
args.model_path = str(app_root)
train.warpDQB = train.S2NRaySamples()
train.motion_graph = train.node_graph()
train.appearace_graph = train.node_graph()
loss_params = train.LossParamsS2()

HOOK = {"at": None, "path": None}
_orig_update_lr = train.GaussianModel.update_learning_rate


def _update_lr_and_snapshot(self, iteration, *p, **k):
    if HOOK["at"] is not None and iteration == HOOK["at"] + 1:      # steps 1..L have been applied
        self.save_ply(HOOK["path"])
        HOOK["at"] = None
    return _orig_update_lr(self, iteration, *p, **k)


train.GaussianModel.update_learning_rate = _update_lr_and_snapshot


def final(t):
    return app_root / "ckt" / f"point_cloud_{t}.ply"


def snap(t):
    return hand_root / "ckt" / f"point_cloud_{t}.ply"


def call(frame_idx, propagate):
    train.training_appearance(train.lp.extract(args), train.op.extract(args), train.pp.extract(args), loss_params,
                              args.test_iterations, args.debug_from, False, frame_idx, args=args,
                              propagate_to_next=propagate)


if not final(0).exists():
    shutil.copyfile(base / "appearance" / "ckt" / "point_cloud_0.ply", final(0))
if not snap(0).exists():
    shutil.copyfile(final(0), snap(0))                 # frame 0 is always handed on finished

times = {}
for t in range(1, K):
    if final(t).exists() and snap(t).exists():
        continue
    t0 = time.time()
    # A: rebuild frame t's starting state from frame t-1's hand-off (TaoGS's --skip_frame path: load, warp, set references)
    args.skip_frame, args.cpc_path = t - 1, str(hand_root)
    call(t - 1, True)
    # B: train frame t for N steps, saving the state after L steps
    args.cpc_path = str(app_root)
    tmp = snap(t).with_suffix(".tmp.ply")
    HOOK.update(at=L if L < N else None, path=str(tmp))
    call(t, False)
    assert final(t).exists(), f"frame {t}: no final checkpoint"
    if L < N:
        assert tmp.exists() and HOOK["at"] is None, f"frame {t}: snapshot at step {L} was not written"
        os.replace(tmp, snap(t))
    else:
        shutil.copyfile(final(t), snap(t))
    times[t] = time.time() - t0
    print(f"WF frame {t} done in {times[t]:.0f}s (N={N}, L={L})", flush=True)
(Path(args.run_root) / "wf_times.json").write_text(json.dumps(dict(N=N, L=L, seconds=times)))
print("WF_DONE", flush=True)
