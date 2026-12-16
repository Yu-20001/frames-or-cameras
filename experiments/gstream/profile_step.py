"""Time breakdown of one 3DGStream training step (same format as experiments/g0/profile_step.py).

Starts at frame --frame (default 5), after running frames 1..frame-1 with the original settings (emulate.py with B=1 s=1).
Each stage runs twice from the same state:
  plain   no timers, synchronize only at both ends; gives plain_ms_per_step (same loop as emulate.train_frame, no evaluation or saving).
  split   synchronize between segments. detach/autograd.grad cut the backward into loss, render and NTC; the gradients are the same.
Stage 1 measures --steps steps (the first 20 are dropped; steps beyond the original 150 just train the NTC longer). Densification statistics
are taken only when iteration > densify_from_iter, so the threshold is kept at the original proportion (the last 20/150 of the steps).
Stage 2 starts after the original stage 1 (150 steps) and measures all 100 steps, including densification every 20 steps;
one warm-up run of stage 2 is discarded first.

Camera-independent part = NTC forward + NTC backward + optimizer + densification (once per step, whatever the number of cameras).
3DGStream has no regularizer (lambda_dxyz = lambda_drot = 0; the loss is L1 + D-SSIM), so reg_share = 0.
usage: profile_step.py [--frame 5] [--steps 150] [--out results/profile_step.json]
"""
import argparse, json, os, random, shutil

import numpy as np
import common
from common import HERE, torch
from gaussian_renderer import render
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim
import emulate as em

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frame", type=int, default=5)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--out", default=f"{HERE}/results/profile_step.json")
a = ap.parse_args()
assert a.frame >= 1 and a.steps >= 20
WARM = 20

safe_state(False)
dataset, opt, pipe, args = common.load_config()
assert opt.lambda_dxyz == 0 and opt.lambda_drot == 0 and opt.batch_size == 1
bg = torch.zeros(3, device="cuda")
work = f"{HERE}/out/_profile"
shutil.rmtree(work, ignore_errors=True)
carry = f"{work}/carry"
carry_ply = f"{carry}/point_cloud/iteration_{args.load_iteration}/point_cloud.ply"
model_path, load_it = em.INIT, args.first_load_iteration
for t in range(1, a.frame):                           # build the starting state of the profiled frame
    g, scene = em.load_frame(dataset, opt, t, model_path, load_it, f"{work}/frame")
    r = em.train_frame(g, scene, opt, pipe, bg, 1, None, carry_ply)
    print(f"[profile] warm-up chain frame {t} psnr {r['psnr']:.3f}", flush=True)
    model_path, load_it = carry, args.load_iteration

S1_NAMES = ["ntc_forward", "render", "image_loss", "backward_loss", "backward_render", "backward_ntc",
            "densify", "optimizer"]
S2_NAMES = ["render", "image_loss", "backward_loss", "backward_render", "densify", "optimizer"]
sync = em.sync


def fresh():
    g, scene = em.load_frame(dataset, opt, a.frame, model_path, load_it, f"{work}/frame")
    g.training_one_frame_setup(opt)
    return g, scene


def pick(stack, scene):
    return em.pick_cameras(stack, scene, 1)[0]


# ---------------- stage 1
dfi = opt.densify_from_iter * a.steps // opt.iterations      # same proportion of statistics steps as the original


def s1_plain(g, scene, stack, lo, hi):
    for it in range(lo, hi):
        g.query_ntc()
        pkgs = em.train_step(g, scene, opt, pipe, bg, stack, 1)
        with torch.no_grad():
            if it - WARM > dfi:
                em.densify_stats(g, pkgs)
            g.ntc_optimizer.step()
            g.ntc_optimizer.zero_grad(set_to_none=True)
    return float("nan")


def photometric(image, gt):
    return (1.0 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * (1.0 - ssim(image, gt))


def split_step(g, scene, stack, t):
    """Render, loss, loss backward, render backward. t collects the end time of each segment."""
    cam = pick(stack, scene)
    pkg = render(cam, g, pipe, bg)
    t.append(sync())
    loss = photometric(pkg["render"], cam.original_image.cuda())
    t.append(sync())
    g_img, = torch.autograd.grad(loss, pkg["render"])
    t.append(sync())
    pkg["render"].backward(g_img)
    t.append(sync())
    return pkg, loss


start = WARM + a.steps
g, scene = fresh()
stack = []
s1_plain(g, scene, stack, 1, WARM + 1)
t0 = sync()
s1_plain(g, scene, stack, WARM + 1, start + 1)
plain1 = (sync() - t0) / a.steps * 1e3
n_gauss = g.get_xyz.shape[0]
with torch.no_grad():
    cam = scene.getTrainCameras()[0]
    resolution, n_cams = [cam.image_width, cam.image_height], len(scene.getTrainCameras())

g, scene = fresh()
stack, acc1 = [], dict.fromkeys(S1_NAMES, 0.0)
for it in range(1, start + 1):
    t = [sync()]
    g.query_ntc()
    xyz, rot = g._new_xyz, g._new_rot
    g._new_xyz, g._new_rot = (v.detach().requires_grad_(True) for v in (xyz, rot))   # separates the render backward from the NTC backward
    leaf_xyz, leaf_rot = g._new_xyz, g._new_rot
    t.append(sync())
    pkg, loss1 = split_step(g, scene, stack, t)
    torch.autograd.backward([xyz, rot], [leaf_xyz.grad, leaf_rot.grad])
    t.append(sync())
    with torch.no_grad():
        if it - WARM > dfi:
            em.densify_stats(g, [pkg])
        t.append(sync())
        g.ntc_optimizer.step()
        g.ntc_optimizer.zero_grad(set_to_none=True)
        t.append(sync())
    if it > WARM:
        for k, d in zip(S1_NAMES, (t[i + 1] - t[i] for i in range(len(S1_NAMES)))):
            acc1[k] += d
seg1 = {k: v / a.steps * 1e3 for k, v in acc1.items()}
loss_seg1 = loss1.item()


# ---------------- stage 2
def s2_start():
    """State after the original stage 1, ready for stage 2 (both measurements use the same random seed)."""
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    g, scene = fresh()
    stack = []
    for it in range(1, opt.iterations + 1):
        g.query_ntc()
        pkgs = em.train_step(g, scene, opt, pipe, bg, stack, 1)
        with torch.no_grad():
            if it > opt.densify_from_iter:
                em.densify_stats(g, pkgs)
            if it < opt.iterations:
                g.ntc_optimizer.step()
                g.ntc_optimizer.zero_grad(set_to_none=True)
    g.update_by_ntc()
    g.training_one_frame_s2_setup(opt)
    return g, scene, stack


n2 = opt.iterations_s2


def s2_plain(g, scene, stack):
    t0 = sync()
    for i in range(1, n2 + 1):
        pkgs = em.train_step(g, scene, opt, pipe, bg, stack, 1)
        with torch.no_grad():
            if i % opt.densification_interval == 0:
                g.adding_and_prune(opt, scene.cameras_extent)
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)
    return (sync() - t0) / n2 * 1e3


s2_plain(*s2_start())                                 # warm-up (first compilation and allocation)
state = s2_start()
added_first = state[0]._added_xyz.shape[0]
plain2 = s2_plain(*state)
added_last = state[0]._added_xyz.shape[0]
g, scene, stack = s2_start()
acc2 = dict.fromkeys(S2_NAMES, 0.0)
for i in range(1, n2 + 1):
    t = [sync()]
    pkg, loss2 = split_step(g, scene, stack, t)
    with torch.no_grad():
        if i % opt.densification_interval == 0:
            g.adding_and_prune(opt, scene.cameras_extent)
        t.append(sync())
        g.optimizer.step()
        g.optimizer.zero_grad(set_to_none=True)
        t.append(sync())
    for k, d in zip(S2_NAMES, (t[i_ + 1] - t[i_] for i_ in range(len(S2_NAMES)))):
        acc2[k] += d
seg2 = {k: v / n2 * 1e3 for k, v in acc2.items()}


def stage(plain, seg, steps):
    total = sum(seg.values())
    indep = sum(seg.get(k, 0.0) for k in ("ntc_forward", "backward_ntc", "densify", "optimizer"))
    if "ntc_forward" in seg:                          # stage-1 densification statistics are per camera, proportional to the number of cameras
        indep -= seg["densify"]
    return dict(steps=steps, plain_ms_per_step=plain, segmented_ms=seg, segmented_total_ms=total,
                segmented_over_plain=total / plain, camera_independent_ms=indep,
                camera_independent_share=indep / total, reg_share=0.0)


gpu, others = common.gpu_info()
s1, s2 = stage(plain1, seg1, a.steps), stage(plain2, seg2, n2)
w1, w2 = opt.iterations, opt.iterations_s2
res = dict(method="3DGStream", scene="flame_steak", frame=a.frame, gaussians=n_gauss, gaussians_added_s2=[added_first, added_last],
           cameras=n_cams, resolution=resolution, iterations_s1=w1, iterations_s2=w2, stage1=s1, stage2=s2,
           frame_weighted=dict(
               plain_ms_per_step=(w1 * plain1 + w2 * plain2) / (w1 + w2),
               camera_independent_share=(w1 * s1["camera_independent_ms"] + w2 * s2["camera_independent_ms"])
               / (w1 * s1["segmented_total_ms"] + w2 * s2["segmented_total_ms"]), reg_share=0.0),
           last_loss=dict(stage1_segmented=loss_seg1, stage2_segmented=loss2.item()),
           gpu=gpu, other_gpu_procs=others, gpu_mem_peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
shutil.rmtree(work)
for name, s in (("stage 1", s1), ("stage 2", s2)):
    print(f"{name}: plain {s['plain_ms_per_step']:.2f} ms/step, segmented {s['segmented_total_ms']:.2f} ms "
          f"({s['segmented_over_plain']:.2f}x), camera-independent {s['camera_independent_share'] * 100:.1f}%")
    for k, v in s["segmented_ms"].items():
        print(f"  {k:18s} {v:7.3f} ms  {v / s['segmented_total_ms'] * 100:5.1f}%")
print("PROFILE_DONE")
