"""E11: where does one Dynamic3DGS training step (frames after the first) spend its time?

Sets up frame 1 exactly like g0.py's sequential schedule, then measures
  (a) the plain loop (d3.get_loss + backward + Adam), with one synchronize at the end: real ms/step,
      plus the GPU utilisation sampled by nvidia-smi while it runs;
  (b) the same computation cut into segments with torch.cuda.synchronize() between them.
The segments in (b) are a copy of Dynamic3DGaussians/train.py:get_loss, only split up.
usage: profile_step.py --seq basketball [--steps 300]
Writes results/<seq>/profile_step.json.
"""
import argparse, copy, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import g0
from g0 import d3, Renderer, params2rendervar
from helpers import l1_loss_v1, l1_loss_v2, weighted_l2_loss_v1, weighted_l2_loss_v2, quat_mult
from external import calc_ssim, build_rotation

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="basketball")
ap.add_argument("--steps", type=int, default=300)
a = ap.parse_args()

g0.META = {s: json.load(open(f"{g0.DATA}/{a.seq}/{s}_meta.json")) for s in ("train", "test")}
f0 = torch.load(f"{HERE}/out/{a.seq}/frame0.pt", weights_only=False)
views = g0.load_views(a.seq, 1, "train")
n_g = f0["snap"]["params"]["means3D"].shape[0]
is_fg = f0["snap"]["params"]["seg_colors"][:, 0] > 0.5


def fresh():
    params = {k: torch.nn.Parameter(v.clone()) for k, v in f0["snap"]["params"].items()}
    variables = dict(f0["vars"])
    variables["max_2D_radius"] = torch.zeros(n_g).cuda()
    opt = d3.initialize_optimizer(params, variables)
    opt.load_state_dict(copy.deepcopy(f0["snap"]["opt"]))
    g0.set_reference(variables, g0.light_of(f0["snap"]), is_fg)
    return params, variables, opt


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ---- (a) plain loop
params, variables, opt = fresh()
todo = []
for _ in range(30):                                   # warm-up
    loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, False)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
                       stdout=subprocess.PIPE, text=True)
t0 = sync()
for _ in range(a.steps):
    loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, False)
    loss.backward()
    with torch.no_grad():
        opt.step(); opt.zero_grad(set_to_none=True)
plain_ms = (sync() - t0) / a.steps * 1e3
smi.terminate()
util = [int(x) for x in smi.stdout.read().split() if x.strip().isdigit()]

# ---- (b) segmented
params, variables, opt = fresh()
plist = list(params.values())
names = ["render_colour", "loss_colour", "render_seg", "loss_seg", "regularisers",
         "backward_colour", "backward_seg", "backward_regularisers", "adam"]
acc = dict.fromkeys(names, 0.0)
todo = []
for it in range(a.steps + 30):
    cur = d3.get_batch(todo, views)
    t = [sync()]
    rv = params2rendervar(params)
    im, radius, _ = Renderer(raster_settings=cur["cam"])(**rv)
    t.append(sync())
    cid = cur["id"]
    im = torch.exp(params["cam_m"][cid])[:, None, None] * im + params["cam_c"][cid][:, None, None]
    l_im = 0.8 * l1_loss_v1(im, cur["im"]) + 0.2 * (1.0 - calc_ssim(im, cur["im"]))
    t.append(sync())
    srv = params2rendervar(params)
    srv["colors_precomp"] = params["seg_colors"]
    seg, _, _ = Renderer(raster_settings=cur["cam"])(**srv)
    t.append(sync())
    l_seg = 0.8 * l1_loss_v1(seg, cur["seg"]) + 0.2 * (1.0 - calc_ssim(seg, cur["seg"]))
    t.append(sync())
    fg_pts, fg_rot = rv["means3D"][is_fg], rv["rotations"][is_fg]
    rel_rot = quat_mult(fg_rot, variables["prev_inv_rot_fg"])
    rot = build_rotation(rel_rot)
    neighbor_pts = fg_pts[variables["neighbor_indices"]]
    curr_offset = neighbor_pts - fg_pts[:, None]
    in_prev = (rot.transpose(2, 1)[:, None] @ curr_offset[:, :, :, None]).squeeze(-1)
    l_rigid = weighted_l2_loss_v2(in_prev, variables["prev_offset"], variables["neighbor_weight"])
    l_rot = weighted_l2_loss_v2(rel_rot[variables["neighbor_indices"]], rel_rot[:, None], variables["neighbor_weight"])
    mag = torch.sqrt((curr_offset ** 2).sum(-1) + 1e-20)
    l_iso = weighted_l2_loss_v1(mag, variables["neighbor_dist"], variables["neighbor_weight"])
    l_floor = torch.clamp(fg_pts[:, 1], min=0).mean()
    l_bg = l1_loss_v2(rv["means3D"][~is_fg], variables["init_bg_pts"]) + l1_loss_v2(rv["rotations"][~is_fg], variables["init_bg_rot"])
    l_col = l1_loss_v2(params["rgb_colors"], variables["prev_col"])
    l_reg = 4.0 * l_rigid + 4.0 * l_rot + 2.0 * l_iso + 2.0 * l_floor + 20.0 * l_bg + 0.01 * l_col
    t.append(sync())
    g_im = torch.autograd.grad(l_im, plist, retain_graph=True, allow_unused=True)
    t.append(sync())
    g_seg = torch.autograd.grad(3.0 * l_seg, plist, retain_graph=True, allow_unused=True)
    t.append(sync())
    g_reg = torch.autograd.grad(l_reg, plist, allow_unused=True)
    t.append(sync())
    with torch.no_grad():
        for p, x, y, z in zip(plist, g_im, g_seg, g_reg):
            gs = [g for g in (x, y, z) if g is not None]
            p.grad = sum(gs[1:], gs[0]) if gs else None
        opt.step(); opt.zero_grad(set_to_none=True)
    t.append(sync())
    if it >= 30:
        for k, d in zip(names, (t[i + 1] - t[i] for i in range(len(names)))):
            acc[k] += d
seg_ms = {k: v / a.steps * 1e3 for k, v in acc.items()}
total = sum(seg_ms.values())
res = dict(seq=a.seq, gaussians=n_g, foreground=int(is_fg.sum()), neighbours=int(f0["vars"]["neighbor_indices"].shape[1]),
           steps=a.steps, plain_ms_per_step=plain_ms, gpu_util_mean=sum(util) / max(len(util), 1), gpu_util_samples=len(util),
           segmented_ms=seg_ms, segmented_total_ms=total, gpu=torch.cuda.get_device_name(0))
os.makedirs(f"{HERE}/results/{a.seq}", exist_ok=True)
json.dump(res, open(f"{HERE}/results/{a.seq}/profile_step.json", "w"), indent=1)
print(f"[{a.seq}] {n_g} gaussians ({res['foreground']} foreground, {res['neighbours']} neighbours each)")
print(f"plain loop {plain_ms:.2f} ms/step, GPU utilisation {res['gpu_util_mean']:.0f}% ({len(util)} samples)")
for k in names:
    print(f"  {k:24s} {seg_ms[k]:6.2f} ms  {seg_ms[k] / total * 100:5.1f}%")
print(f"  {'sum of segments':24s} {total:6.2f} ms")
print("PROFILE_DONE")
