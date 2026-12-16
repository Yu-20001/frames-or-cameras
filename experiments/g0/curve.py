"""Within-frame convergence curve for sequential Dynamic3DGS training.

For frames 1..F (trained sequentially, exactly as `seq` in g0.py) record every EVERY steps:
  - test PSNR on the held-out cameras,
  - remaining position error of foreground Gaussians: mean |x_k - x_final| divided by
    mean |x_prev_final - x_final| (1.0 = still where the previous frame ended, 0 = converged).
This shows how much of a frame's motion is already recovered at the step where a wavefront
schedule would release the next frame (N/P).

Usage: curve.py --seq basketball --frames 12     -> out/<seq>/curve_<frames>.json
"""
import argparse, copy, json, os, random
import torch
import g0
from g0 import d3, F, N_REST, update_params_and_optimizer, params2rendervar, Renderer, calc_psnr

EVERY = 25


@torch.no_grad()
def test_psnr(params, views):
    rv = params2rendervar(params)
    return sum(calc_psnr(Renderer(raster_settings=v["cam"])(**rv)[0].clamp(0, 1), v["im"]).mean().item()
               for v in views) / len(views)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(g0.HERE, "out"))
    a = ap.parse_args()
    g0.META = {s: json.load(open(f"{g0.DATA}/{a.seq}/{s}_meta.json")) for s in ("train", "test")}
    f0 = torch.load(f"{a.out}/{a.seq}/frame0.pt", weights_only=False)
    is_fg = f0["snap"]["params"]["seg_colors"][:, 0] > 0.5
    n_g = is_fg.shape[0]
    params = {k: torch.nn.Parameter(v.clone()) for k, v in f0["snap"]["params"].items()}
    variables = dict(f0["vars"]); variables["max_2D_radius"] = torch.zeros(n_g).cuda()
    optimizer = d3.initialize_optimizer(params, variables)
    optimizer.load_state_dict(copy.deepcopy(f0["snap"]["opt"]))
    prev = g0.light_snap(params)          # final of t-2 (for velocity); equals t-1 at t=1
    frames = []
    for t in range(1, a.frames):
        random.seed(1000 + t); torch.manual_seed(1000 + t)
        views, tviews, todo = g0.load_views(a.seq, t, "train"), g0.load_views(a.seq, t, "test"), []
        ref = g0.light_snap(params)       # final of t-1
        g0.set_reference(variables, ref, is_fg)
        new_pts = ref["pts"] + (ref["pts"] - prev["pts"])
        new_rot = F.normalize(ref["rot"] + (ref["rot"] - prev["rot"]))
        params = update_params_and_optimizer({"means3D": new_pts, "unnorm_rotations": new_rot}, params, optimizer)
        steps, psnr, pts = [0], [test_psnr(params, tviews)], [params["means3D"].detach()[is_fg].clone()]
        for i in range(N_REST):
            loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, False)
            loss.backward()
            with torch.no_grad():
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            if (i + 1) % EVERY == 0:
                steps.append(i + 1); psnr.append(test_psnr(params, tviews))
                pts.append(params["means3D"].detach()[is_fg].clone())
        final, base = pts[-1], ref["pts"][is_fg]
        # only Gaussians that actually moved this frame, so static ones do not dilute the ratio
        moved = (final - base).norm(dim=-1)
        sel = moved > moved.quantile(0.9)
        denom = moved[sel].mean().item()
        err = [((p - final).norm(dim=-1)[sel].mean().item()) / denom for p in pts]
        frames.append({"frame": t, "steps": steps, "test_psnr": psnr, "pos_err_ratio": err,
                       "motion_top10pct_mean": denom})
        prev = ref
        print(f"[{a.seq}] t={t} psnr@0/125/250/500/2000 = "
              + " ".join(f"{psnr[steps.index(k)]:.2f}" for k in (0, 125, 250, 500, 2000))
              + " | pos err @0/125/250/500 = " + " ".join(f"{err[steps.index(k)]:.2f}" for k in (0, 125, 250, 500)),
              flush=True)
        json.dump({"seq": a.seq, "every": EVERY, "frames": frames}, open(f"{a.out}/{a.seq}/curve_{a.frames}.json", "w"))
