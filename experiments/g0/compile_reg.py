"""E15: how much of the regulariser time (61% of a step in E11) does torch.compile remove?

Same frame-1 setup as profile_step.py. Measures, on one GPU:
  (a) regularisers alone, forward + backward, eager vs torch.compile (default and max-autotune-no-cudagraphs);
  (b) the whole training step (d3.get_loss + backward + Adam) with the regulariser part eager vs compiled.
The regulariser code is a copy of Dynamic3DGaussians/train.py:get_loss (same as profile_step.py), with the
same loss weights; third_party stays unmodified. Also checks that compiled and eager give the same loss and
gradients.
usage: compile_reg.py --seq basketball [--steps 300]
Writes results/<seq>/compile_reg.json.
"""
import argparse, copy, json, os, sys, time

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


def reg_loss(means, unnorm_rot, rgb, fg, prev_inv_rot_fg, prev_offset, nbr_idx, nbr_w, nbr_dist,
             init_bg_pts, init_bg_rot, prev_col):
    rot_n = torch.nn.functional.normalize(unnorm_rot)
    fg_pts, fg_rot = means[fg], rot_n[fg]
    rel_rot = quat_mult(fg_rot, prev_inv_rot_fg)
    rot = build_rotation(rel_rot)
    neighbor_pts = fg_pts[nbr_idx]
    curr_offset = neighbor_pts - fg_pts[:, None]
    in_prev = (rot.transpose(2, 1)[:, None] @ curr_offset[:, :, :, None]).squeeze(-1)
    l_rigid = weighted_l2_loss_v2(in_prev, prev_offset, nbr_w)
    l_rot = weighted_l2_loss_v2(rel_rot[nbr_idx], rel_rot[:, None], nbr_w)
    mag = torch.sqrt((curr_offset ** 2).sum(-1) + 1e-20)
    l_iso = weighted_l2_loss_v1(mag, nbr_dist, nbr_w)
    l_floor = torch.clamp(fg_pts[:, 1], min=0).mean()
    l_bg = l1_loss_v2(means[~fg], init_bg_pts) + l1_loss_v2(rot_n[~fg], init_bg_rot)
    l_col = l1_loss_v2(rgb, prev_col)
    return 4.0 * l_rigid + 4.0 * l_rot + 2.0 * l_iso + 2.0 * l_floor + 20.0 * l_bg + 0.01 * l_col


def reg_args(params, variables):
    # the fg mask is fixed after frame 0 (seg_colors are not trained), so it is passed in, like is_fg in get_loss
    return (params["means3D"], params["unnorm_rotations"], params["rgb_colors"], is_fg,
            variables["prev_inv_rot_fg"], variables["prev_offset"], variables["neighbor_indices"],
            variables["neighbor_weight"], variables["neighbor_dist"], variables["init_bg_pts"],
            variables["init_bg_rot"], variables["prev_col"])


def make_loss(reg):
    def get_loss(params, cur, variables):
        rv = params2rendervar(params)
        rv["means2D"].retain_grad()
        im, radius, _ = Renderer(raster_settings=cur["cam"])(**rv)
        cid = cur["id"]
        im = torch.exp(params["cam_m"][cid])[:, None, None] * im + params["cam_c"][cid][:, None, None]
        l_im = 0.8 * l1_loss_v1(im, cur["im"]) + 0.2 * (1.0 - calc_ssim(im, cur["im"]))
        srv = params2rendervar(params)
        srv["colors_precomp"] = params["seg_colors"]
        seg, _, _ = Renderer(raster_settings=cur["cam"])(**srv)
        l_seg = 0.8 * l1_loss_v1(seg, cur["seg"]) + 0.2 * (1.0 - calc_ssim(seg, cur["seg"]))
        return l_im + 3.0 * l_seg + reg(*reg_args(params, variables))
    return get_loss


variants = {"eager": reg_loss,
            "compile": torch.compile(reg_loss),
            "compile_max_autotune": torch.compile(reg_loss, mode="max-autotune-no-cudagraphs")}
res = dict(seq=a.seq, gaussians=n_g, foreground=int(is_fg.sum()), steps=a.steps, gpu=torch.cuda.get_device_name(0),
           torch=torch.__version__, reg_ms={}, step_ms={}, compile_s={}, check={})

# ---- correctness: same loss and gradients. At the fresh state every regulariser is ~0 (parameters equal the
# reference), so compare at a perturbed state instead; otherwise only round-off is compared.
params, variables, _ = fresh()
torch.manual_seed(0)
with torch.no_grad():
    params["means3D"] += 1e-3 * torch.randn_like(params["means3D"])
    params["unnorm_rotations"] += 1e-2 * torch.randn_like(params["unnorm_rotations"])
    params["rgb_colors"] += 1e-2 * torch.randn_like(params["rgb_colors"])
ref_l = reg_loss(*reg_args(params, variables)); ref_g = torch.autograd.grad(ref_l, [params["means3D"], params["unnorm_rotations"], params["rgb_colors"]])
for name, fn in variants.items():
    t0 = time.perf_counter()
    l = fn(*reg_args(params, variables)); g = torch.autograd.grad(l, [params["means3D"], params["unnorm_rotations"], params["rgb_colors"]])
    res["compile_s"][name] = sync() - t0
    res["check"][name] = dict(loss_rel=abs(l.item() - ref_l.item()) / abs(ref_l.item()),
                              grad_rel=[((x - y).norm() / y.norm()).item() for x, y in zip(g, ref_g)])
    print(f"{name}: first call {res['compile_s'][name]:.1f}s, check {res['check'][name]}", flush=True)

# ---- (a) regularisers alone
for name, fn in variants.items():
    params, variables, _ = fresh()
    plist = [params["means3D"], params["unnorm_rotations"], params["rgb_colors"]]
    for _ in range(20):
        torch.autograd.grad(fn(*reg_args(params, variables)), plist)
    t0 = sync()
    for _ in range(a.steps):
        torch.autograd.grad(fn(*reg_args(params, variables)), plist)
    res["reg_ms"][name] = (sync() - t0) / a.steps * 1e3
    print(f"regularisers fwd+bwd {name}: {res['reg_ms'][name]:.2f} ms", flush=True)

# ---- (b) whole step
for name, fn in variants.items():
    get_loss = make_loss(fn)
    params, variables, opt = fresh()
    todo = []
    for it in range(a.steps + 30):
        if it == 30:
            t0 = sync()
        loss = get_loss(params, d3.get_batch(todo, views), variables)
        loss.backward()
        with torch.no_grad():
            opt.step(); opt.zero_grad(set_to_none=True)
    res["step_ms"][name] = (sync() - t0) / a.steps * 1e3
    print(f"whole step {name}: {res['step_ms'][name]:.2f} ms", flush=True)

# reference: E11's d3.get_loss plain loop
params, variables, opt = fresh()
todo = []
for it in range(a.steps + 30):
    if it == 30:
        t0 = sync()
    loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, False)
    loss.backward()
    with torch.no_grad():
        opt.step(); opt.zero_grad(set_to_none=True)
res["step_ms"]["d3_get_loss"] = (sync() - t0) / a.steps * 1e3
print(f"whole step d3.get_loss: {res['step_ms']['d3_get_loss']:.2f} ms", flush=True)

os.makedirs(f"{HERE}/results/{a.seq}", exist_ok=True)
json.dump(res, open(f"{HERE}/results/{a.seq}/compile_reg.json", "w"), indent=1)
print("COMPILE_DONE")
