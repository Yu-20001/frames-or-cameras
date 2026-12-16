"""Single-GPU emulation of 3DGStream with a camera split, fewer steps or an early handoff. third_party is not modified.

The per-frame loop is adapted from train_frames.py:training_one_frame of 3DGStream (MIT License, Copyright (c) 2024 Jac Sun), with these options added:
  --b B           draw B different training cameras per step, average their image losses, one backward (emulates B GPUs with one camera each).
  --n-scale s     multiply steps per frame by s (with --b, e.g. B=4 s=0.25: same images per frame, a quarter of the steps).
  --steps-scale s the same scaling, for B=1 only (the shortened sequential control).
  --handoff L     the next frame starts from this frame's Gaussians (after the NTC transform) at stage-1 step L; this frame still runs to the end.
The densification schedule scales with s (see schedule()); learning rates do not.
For B>1 the screen-space gradients for densification are accumulated per camera and multiplied by B, which keeps the threshold's single-camera meaning.
With B=1, s=1 and no --handoff this is the original training, with the same order of random calls.

usage: emulate.py --name b4s025 --b 4 --n-scale 0.25 [--frames 50] [--handoff L]
Writes results/<name>.json. --frames includes frame 0 (initial 3DGS, not trained).
"""
import argparse, json, os, shutil, time
from random import randint

import common
from common import DATA, HERE, SUITE, torch
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim

INIT = f"{SUITE}/flame_steak_init"


def half_up(x):
    return max(1, int(x + 0.5))


def schedule(opt, scale):
    """Multiply the steps by scale. Stage 1 accumulates densification gradients only in its last (iterations - densify_from_iter) steps, and stage 2
    densifies every densification_interval steps. Both scale too; otherwise a short schedule would never add a Gaussian."""
    window = opt.iterations - opt.densify_from_iter
    if scale != 1:
        s1, s2 = half_up(opt.iterations * scale), half_up(opt.iterations_s2 * scale)
        opt.densify_from_iter = s1 - half_up(window * scale)
        opt.densification_interval = half_up(opt.densification_interval * scale)
        opt.iterations, opt.iterations_s2 = s1, s2
    return dict(iterations_s1=opt.iterations, iterations_s2=opt.iterations_s2,
                densify_from_iter=opt.densify_from_iter, densification_interval=opt.densification_interval)


def evaluate(scene, pipe, bg):
    """Same test PSNR (cam00) as train_frames.py:training_report."""
    with torch.no_grad():
        cams = scene.getTestCameras()
        total = 0.0
        for c in cams:
            image = torch.clamp(render(c, scene.gaussians, pipe, bg)["render"], 0.0, 1.0)
            gt = torch.clamp(c.original_image.cuda(), 0.0, 1.0)
            total += psnr(image, gt).mean().double()
        return float(total / len(cams))


def load_frame(dataset, opt, frame, model_path, load_iteration, output_path):
    dataset.source_path = f"{DATA}/frame{frame:06d}"
    dataset.model_path, dataset.output_path = model_path, output_path
    os.makedirs(output_path, exist_ok=True)
    gaussians = GaussianModel(dataset.sh_degree, opt.rotate_sh)
    scene = Scene(dataset, gaussians, load_iteration=load_iteration, shuffle=False)
    return gaussians, scene


def init_psnr():
    """Frame 0: PSNR of the initial 3DGS on cam00."""
    dataset, opt, pipe, args = common.load_config()
    tmp = f"{HERE}/out/_init_{os.getpid()}"
    gaussians, scene = load_frame(dataset, opt, 0, INIT, args.first_load_iteration, tmp)
    value = evaluate(scene, pipe, torch.zeros(3, device="cuda"))
    os.rmdir(tmp)                                     # loading the initial model writes nothing
    return value


def pick_cameras(stack, scene, b):
    """Draw b different cameras. With b=1 the random calls match the original program."""
    chosen = []
    for _ in range(b):
        if not stack:
            stack.extend(scene.getTrainCameras().copy())
        names = {c.image_name for c in chosen}
        free = [i for i, c in enumerate(stack) if c.image_name not in names]
        if not free:                                  # everything left in the stack was already drawn: start a new round
            stack.extend(scene.getTrainCameras().copy())
            free = [i for i, c in enumerate(stack) if c.image_name not in names]
        chosen.append(stack.pop(free[randint(0, len(free) - 1)]))
    return chosen


def train_step(gaussians, scene, opt, pipe, bg, stack, b):
    """Render, loss and backward of one step. Returns the render_pkg of every camera."""
    loss = torch.tensor(0.).cuda()
    pkgs = []
    for cam in pick_cameras(stack, scene, b):
        pkg = render(cam, gaussians, pipe, bg)
        image, gt = pkg["render"], cam.original_image.cuda()
        loss += (1.0 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * (1.0 - ssim(image, gt))
        pkgs.append(pkg)
    loss /= b
    loss.backward()
    return pkgs


def densify_stats(gaussians, pkgs):
    b = len(pkgs)
    for pkg in pkgs:
        vis, radii, vsp = pkg["visibility_filter"], pkg["radii"], pkg["viewspace_points"]
        if b > 1:
            vsp.grad.mul_(b)
        gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], radii[vis])
        gaussians.add_densification_stats(vsp, vis)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def train_frame(gaussians, scene, opt, pipe, bg, b, handoff=None, handoff_ply=None):
    """The original two-stage training. Returns PSNR and training-only seconds (no loading, evaluation or saving).
    handoff_ply: where the next frame's start is written (stage-1 step handoff; None means the last step, the original behavior)."""
    L = opt.iterations if handoff is None else handoff
    assert 1 <= L <= opt.iterations, f"--handoff {L} is outside the {opt.iterations} steps of stage 1"
    stack = []
    gaussians.training_one_frame_setup(opt)
    excluded = 0.0
    t0 = sync()
    for it in range(1, opt.iterations + 1):
        if it % 1000 == 0:
            gaussians.oneupSHdegree()
        gaussians.query_ntc()
        pkgs = train_step(gaussians, scene, opt, pipe, bg, stack, b)
        with torch.no_grad():
            if it == opt.iterations:
                t = sync()
                psnr_s1 = evaluate(scene, pipe, bg)
                excluded += sync() - t
            if it == L and handoff_ply:
                t = sync()
                gaussians.save_ply(handoff_ply, "all")        # what the original program saves at the last step
                excluded += sync() - t
            if it > opt.densify_from_iter:
                densify_stats(gaussians, pkgs)
            if it < opt.iterations:
                gaussians.ntc_optimizer.step()
                gaussians.ntc_optimizer.zero_grad(set_to_none=True)
    t1 = sync()
    s1_s, excluded = t1 - t0 - excluded, 0.0
    gaussians.update_by_ntc()
    gaussians.training_one_frame_s2_setup(opt)
    end = opt.iterations + opt.iterations_s2
    for it in range(opt.iterations + 1, end + 1):
        pkgs = train_step(gaussians, scene, opt, pipe, bg, stack, b)
        with torch.no_grad():
            if it == end:
                t = sync()
                psnr_s2 = evaluate(scene, pipe, bg)
                excluded += sync() - t
            if (it - opt.iterations) % opt.densification_interval == 0:
                gaussians.adding_and_prune(opt, scene.cameras_extent)
            if it < end:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
    s2_s = sync() - t1 - excluded
    return dict(psnr_s1=psnr_s1, psnr=psnr_s2, train_s1_s=s1_s, train_s2_s=s2_s,
                points_added=int(gaussians._added_xyz.shape[0]))


def run(name, frames, b, scale, handoff, quiet=False):
    safe_state(quiet)                                 # same random seed as the original program
    dataset, opt, pipe, args = common.load_config()
    sched = schedule(opt, scale)
    bg = torch.zeros(3, device="cuda")
    work = f"{HERE}/out/{name}"
    shutil.rmtree(work, ignore_errors=True)
    carry = f"{work}/carry"
    carry_ply = f"{carry}/point_cloud/iteration_{args.load_iteration}/point_cloud.ply"
    p0 = init_psnr()
    model_path, load_it, records = INIT, args.first_load_iteration, []
    for t in range(1, frames):
        t_start = sync()
        gaussians, scene = load_frame(dataset, opt, t, model_path, load_it, f"{work}/frame")
        r = train_frame(gaussians, scene, opt, pipe, bg, b, handoff, carry_ply)
        r = dict(frame=t, **r, seconds=sync() - t_start)
        records.append(r)
        print(f"[{name}] frame {t} psnr {r['psnr']:.3f} (s1 {r['psnr_s1']:.3f}) "
              f"train {r['train_s1_s'] + r['train_s2_s']:.2f}s total {r['seconds']:.2f}s", flush=True)
        model_path, load_it = carry, args.load_iteration
        del gaussians, scene
        torch.cuda.empty_cache()
    mean = lambda k: sum(r[k] for r in records) / len(records)
    gpu, others = common.gpu_info()
    res = dict(name=name, b=b, scale=scale, handoff=handoff, **sched, init_psnr_frame0=p0,
               mean_psnr_trained=mean("psnr"), mean_psnr_with_frame0=(p0 + mean("psnr") * len(records)) / frames,
               mean_psnr_s1=mean("psnr_s1"), mean_train_s=mean("train_s1_s") + mean("train_s2_s"),
               mean_seconds=mean("seconds"), images_per_frame=b * (opt.iterations + opt.iterations_s2),
               gpu=gpu, other_gpu_procs=others,
               gpu_mem_peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20, frames=records)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    json.dump(res, open(f"{HERE}/results/{name}.json", "w"), indent=1)
    shutil.rmtree(work)
    print(f"EMULATE_DONE {name} mean PSNR {res['mean_psnr_trained']:.3f} dB, train {res['mean_train_s']:.2f} s/frame, "
          f"wall {res['mean_seconds']:.2f} s/frame")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames", type=int, default=50, help="including frame 0")
    ap.add_argument("--b", type=int, default=1)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--n-scale", type=float)
    g.add_argument("--steps-scale", type=float)
    ap.add_argument("--handoff", type=int, default=None)
    a = ap.parse_args()
    if a.steps_scale is not None and a.b != 1:
        ap.error("--steps-scale is for B=1 only; use --n-scale for B>1")
    if not 1 <= a.b <= 20:
        ap.error("there are only 20 training cameras")
    if a.frames < 2:
        ap.error("--frames must be at least 2 (frame 0 is not trained)")
    run(a.name, a.frames, a.b, a.n_scale or a.steps_scale or 1, a.handoff)
