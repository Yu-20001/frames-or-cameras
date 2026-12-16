"""Run the authors' unmodified train_frames.py on frames 1..N-1 and record test PSNR and seconds per frame.
usage: baseline.py --frames 50 --out results/baseline_50.json
Frame 0 is the initial 3DGS (not trained); its PSNR on cam00 is computed separately.
It only wraps train_frames.train_one_frame and keeps the PSNR and times that it returns."""
import argparse, json, os, shutil, time
import common
from common import DATA, HERE, torch

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=50, help="including frame 0")
ap.add_argument("--out", required=True)
ap.add_argument("--work", default=None, help="training output directory (default out/<result name>)")
a = ap.parse_args()
name = os.path.splitext(os.path.basename(a.out))[0]
work = os.path.abspath(a.work or f"{HERE}/out/{name}")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)

import train_frames as tf
from emulate import init_psnr

lp, op, pp, args = common.load_args()
args.video_path, args.output_path = DATA, work
args.frame_start, args.frame_end = 1, a.frames
args.quiet = False
p0 = init_psnr()
records, original = [], tf.train_one_frame


def wrapped(lp_, op_, pp_, args_):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = original(lp_, op_, pp_, args_)
    torch.cuda.synchronize()
    r = dict(frame=int(os.path.basename(args_.source_path)[5:]), psnr_s1=float(res["stage1/psnr_0"]),
             psnr=float(res["stage2/psnr_0"]), seconds=time.perf_counter() - t0, stage1_s=res["stage1/time"],
             stage2_s=res["stage2/time"], points_s2=int(res["stage2/points_num_0"]))
    records.append(r)
    print(f"[baseline] frame {r['frame']} psnr {r['psnr']:.3f} (s1 {r['psnr_s1']:.3f}) {r['seconds']:.2f}s", flush=True)
    return res


tf.train_one_frame = wrapped
os.chdir(work)
tf.train_frames(lp, op, pp, args)
assert [r["frame"] for r in records] == list(range(1, a.frames)), "unexpected number of frames"
mean = lambda k: sum(r[k] for r in records) / len(records)
gpu, others = common.gpu_info()
res = dict(name=name, code="third_party train_frames.py (unmodified)", iterations_s1=args.iterations,
           iterations_s2=args.iterations_s2, init_psnr_frame0=p0, mean_psnr_trained=mean("psnr"),
           mean_psnr_with_frame0=(p0 + sum(r["psnr"] for r in records)) / a.frames,
           mean_psnr_s1=mean("psnr_s1"), mean_seconds=mean("seconds"), mean_stage1_s=mean("stage1_s"),
           mean_stage2_s=mean("stage2_s"), gpu=gpu, other_gpu_procs=others, frames=records)
os.makedirs(os.path.dirname(os.path.abspath(f"{HERE}/{a.out}" if not os.path.isabs(a.out) else a.out)), exist_ok=True)
json.dump(res, open(a.out if os.path.isabs(a.out) else f"{HERE}/{a.out}", "w"), indent=1)
shutil.rmtree(work)                                   # per-frame ply files and images are large; the numbers are in the json
print(f"BASELINE_DONE mean PSNR {res['mean_psnr_trained']:.3f} dB, {res['mean_seconds']:.2f} s/frame")
