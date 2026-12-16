"""G0 veto experiment: quality of sequential / group / wavefront schedules on Dynamic3DGS.

The schedule only changes WHICH state each frame starts from and regularises against,
so it is simulated exactly on one GPU by training frames one after another and keeping
intermediate snapshots of the previous frames.

Schedules (N = iterations per frame, P = number of frames trained concurrently):
  seq        frame t starts from the final state of t-1 (original Dynamic3DGS).
  wfP        wavefront: frame t starts when t-1 has done N/P steps, from that partial state.
  wfrP       wavefront + refresh: as wfP, and every REFRESH steps the regularisation
             reference is replaced by the newest state of t-1 available at that wall time.
  groupP     groups of P frames, all starting from the final state of the last frame of the
             previous group (HiCoM-P / TrackerSplat style), no motion extrapolation.
  groupxP    as groupP, but frame at offset j starts from base + j * velocity.
  seqnK      sequential, but only K iterations per frame (what you get by simply cutting the
             per-frame budget; also the state chain that wfP hands from frame to frame when K = N/P).
  wfN<n>L<l> wavefront with n iterations per frame, handing the state on after l iterations.
  groupPiK   as groupP with K times the iterations per frame (checks whether the group
             baseline is merely under-trained).
  wfcN<n>L<l>  as wfN, but the velocity uses t-2's state at the same step l (consistent maturity).
  wfccN<n>L<l> wfc + correction after handoff (Parareal-style predictor-corrector): when t-1 finishes
             (i.e. when t has done n-l steps), t's means/rotations get G(final) - G(partial) added, where
             G(x_{t-1}, x_{t-2}) = 2 x_{t-1} - x_{t-2} is the extrapolation that built t's start, colours get
             final - partial of t-1, and the regulariser reference becomes t-1's final state. Adam state is kept.
  wfccN<n>L<l>a<α>  as wfcc, the shift multiplied by α: a scalar estimate of d(state after n-l steps)/d(start),
             read from the measured convergence curve (fraction of the start's position error left after
             n-l steps, results/<seq>/curve_12.json pos_err_ratio), not tuned.
  wfcrN<n>L<l> wfc + only the reference update of wfcc (no parameter shift); separates the two effects.
  bPNn[xS]   sequential, n optimizer steps per frame, each step averaging the loss of P cameras
             (emulates synchronous data parallelism on P GPUs); optional learning-rate multiplier S.
  bPNng / bPNne  as bPNn with Adam rescaled for the batch of P cameras, the way multi-GPU 3DGS trainers do it:
             g = gsplat simple_trainer.py: lr * sqrt(P), eps / sqrt(P), betas 1 - P * (1 - beta);
             e = Grendel: lr * sqrt(P), betas beta ** P, eps unchanged.

Usage: g0.py --seq basketball --frames 50 --sched seq wf8 group8 ...
"""
import argparse, copy, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "Dynamic3DGaussians"))
sys.path.insert(0, os.path.join(HERE, "third_party", "diff-gaussian-rasterization-w-depth"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from helpers import setup_camera, params2rendervar
from external import calc_psnr, calc_ssim, densify, update_params_and_optimizer
import train as d3

DATA = os.path.join(HERE, "data", "data")
N_FIRST, N_REST, SNAP_EVERY, REFRESH = 10000, 2000, 25, 100
SEED = 1          # --seed; changes the camera order of every frame after the first (frame 0 is shared)


def load_views(seq, t, split):
    md = META[split]
    out = []
    for c in range(len(md["fn"][t])):
        fn = md["fn"][t][c]
        cam = setup_camera(md["w"], md["h"], md["k"][t][c], md["w2c"][t][c], near=1.0, far=100)
        im = torch.tensor(np.array(Image.open(f"{DATA}/{seq}/ims/{fn}"))).float().cuda().permute(2, 0, 1) / 255
        d = {"cam": cam, "im": im, "id": c}
        if split == "train":
            seg = np.array(Image.open(f"{DATA}/{seq}/seg/{fn.replace('.jpg', '.png')}")).astype(np.float32)
            seg = torch.tensor(seg).float().cuda()
            d["seg"] = torch.stack((seg, torch.zeros_like(seg), 1 - seg))
        out.append(d)
    return out


def full_snap(params, optimizer):
    return {"params": {k: v.detach().clone() for k, v in params.items()},
            "opt": copy.deepcopy(optimizer.state_dict())}


def light_snap(params):
    return {"pts": params["means3D"].detach().clone(),
            "rot": F.normalize(params["unnorm_rotations"]).detach().clone(),
            "col": params["rgb_colors"].detach().clone()}


def light_of(full):
    p = full["params"]
    return {"pts": p["means3D"].clone(), "rot": F.normalize(p["unnorm_rotations"]).clone(),
            "col": p["rgb_colors"].clone()}


def set_reference(variables, ref, is_fg):
    inv = ref["rot"][is_fg].clone()
    inv[:, 1:] = -inv[:, 1:]
    fg = ref["pts"][is_fg]
    variables["prev_inv_rot_fg"] = inv
    variables["prev_offset"] = fg[variables["neighbor_indices"]] - fg[:, None]
    variables["prev_col"] = ref["col"]


@torch.no_grad()
def evaluate(params, train_views, test_views, cc=None):
    rv = params2rendervar(params)
    res = {}
    ps, ss, pc = [], [], []
    for n, v in enumerate(test_views):
        raw, _, _ = Renderer(raster_settings=v["cam"])(**rv)
        im = raw.clamp(0, 1)
        ps.append(calc_psnr(im, v["im"]).mean().item())
        ss.append(calc_ssim(im, v["im"]).item())
        if cc is not None:
            a, b = cc[n]
            pc.append(calc_psnr((a[:, None, None] * im + b[:, None, None]).clamp(0, 1), v["im"]).mean().item())
    res["test_psnr"], res["test_ssim"] = float(np.mean(ps)), float(np.mean(ss))
    if pc:
        res["test_psnr_cc"] = float(np.mean(pc))
    ps = []
    for v in train_views:
        im, _, _ = Renderer(raster_settings=v["cam"])(**rv)
        c = v["id"]
        im = torch.exp(params["cam_m"][c])[:, None, None] * im + params["cam_c"][c][:, None, None]
        ps.append(calc_psnr(im.clamp(0, 1), v["im"]).mean().item())
    res["train_psnr"] = float(np.mean(ps))
    return res


def train_first(seq, path):
    random.seed(0); torch.manual_seed(0)
    md = META["train"]
    cwd = os.getcwd(); os.chdir(os.path.dirname(DATA))  # d3 reads ./data/<seq>/init_pt_cld.npz
    params, variables = d3.initialize_params(seq, md)
    os.chdir(cwd)
    optimizer = d3.initialize_optimizer(params, variables)
    views, todo = load_views(seq, 0, "train"), []
    t0 = time.time()
    for i in range(N_FIRST):
        loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, True)
        loss.backward()
        with torch.no_grad():
            params, variables = densify(params, variables, optimizer, i)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
    variables = d3.initialize_post_first_timestep(params, variables, optimizer)
    keep = ["scene_radius", "neighbor_indices", "neighbor_weight", "neighbor_dist", "init_bg_pts", "init_bg_rot"]
    ev = evaluate(params, views, load_views(seq, 0, "test"))
    ev["seconds"] = time.time() - t0
    torch.save({"snap": full_snap(params, optimizer), "vars": {k: variables[k] for k in keep}, "eval": ev}, path)
    print(f"[{seq}] frame 0: {params['means3D'].shape[0]} gaussians, {ev}", flush=True)


def parse(s):
    """Schedule name -> dict(kind, P, n_iter, rel). rel = step at which a frame hands its state on."""
    if s == "seq":
        return dict(kind="wf", P=1, n_iter=N_REST, rel=N_REST)
    m = re.fullmatch(r"seqn(\d+)", s)
    if m:
        return dict(kind="wf", P=1, n_iter=int(m[1]), rel=int(m[1]))
    m = re.fullmatch(r"b(\d+)N(\d+)(?:x([\d.]+))?([ge])?", s)
    if m:
        # synchronous data parallelism inside a frame, emulated: every optimizer step averages the loss of
        # P different cameras (what P GPUs with one camera each would compute), N optimizer steps per frame,
        # so P*N images per frame. Optional learning-rate multiplier (e.g. x2.83 = sqrt(8)), or g / e: Adam
        # rescaled for the batch (see the module docstring).
        return dict(kind="wf", P=1, n_iter=int(m[2]), rel=int(m[2]), batch=int(m[1]), lr=float(m[3] or 1),
                    adam=m[4])
    m = re.fullmatch(r"(wfcc|wfcr|wfc|wf)N(\d+)L(\d+)(?:b(\d+))?(?:a([\d.]+))?", s)
    if m:
        # wfc: velocity from t-2's state at the same step (rel) as t-1, so the handoff chain is exactly seqn<rel>
        # optional bB: both directions at once, every step averages B cameras (N/L frames in flight x B GPUs each)
        return dict(kind=m[1], P=None, n_iter=int(m[2]), rel=int(m[3]), batch=int(m[4] or 1), alpha=float(m[5] or 1))
    m = re.fullmatch(r"(groupx|group)(\d+)(?:i(\d+))?", s)
    if m:
        return dict(kind=m[1], P=int(m[2]), n_iter=N_REST * int(m[3] or 1), rel=None)
    m = re.fullmatch(r"(wfr|wf)(\d+)", s)
    if m:
        return dict(kind=m[1], P=int(m[2]), n_iter=N_REST, rel=N_REST // int(m[2]))
    raise ValueError(s)


@torch.no_grad()
def fit_cc(f0, seq):
    """Per test camera, per channel affine colour fit (a*render+b ~ photo) on frame 0.

    The test cameras have no learned colour correction (cam_m / cam_c exist only for training
    cameras), so raw test PSNR is dominated by camera colour mismatch. The fit uses only the shared
    frame-0 model, so every schedule is corrected with exactly the same numbers.
    """
    rv = params2rendervar(f0["snap"]["params"])
    out = []
    for v in load_views(seq, 0, "test"):
        x = Renderer(raster_settings=v["cam"])(**rv)[0].clamp(0, 1).reshape(3, -1)
        y = v["im"].reshape(3, -1)
        xm, ym = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
        a = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
        out.append((a, ym[:, 0] - a * xm[:, 0]))
    return out


def scale_adam(optimizer, groups0, batch, rule):
    """Rescale frame-0 Adam settings for steps that average `batch` cameras."""
    for g, base in zip(optimizer.param_groups, groups0):
        g["lr"] = base["lr"] * batch ** 0.5
        b1, b2 = base["betas"]
        if rule == "g":
            g["betas"] = (1 - batch * (1 - b1), 1 - batch * (1 - b2))
            g["eps"] = base["eps"] / batch ** 0.5
        elif rule == "e":
            g["betas"] = (b1 ** batch, b2 ** batch)
            g["eps"] = base["eps"]
        else:
            raise ValueError(rule)


def start_frame(f0, init, ref, prev, j=1.0, lr_scale=1.0, adam=None, batch=1):
    """The state one frame starts training from: (params, variables, optimizer).

    init  full_snap (parameters + Adam state) the frame continues from
    ref   light snap the regularisers reference; also the base of the motion extrapolation
    prev  light snap one frame before ref; the frame starts at ref + j * (ref - prev)
    The single-GPU emulation in run() and the multi-GPU runners (experiments/mgpu) both call this, so a
    frame starts identically in both.
    """
    n_g = f0["snap"]["params"]["means3D"].shape[0]
    is_fg = f0["snap"]["params"]["seg_colors"][:, 0] > 0.5
    lr0 = [g["lr"] for g in f0["snap"]["opt"]["param_groups"]]   # learning rates after frame 0 (fixed groups are 0)
    params = {k: torch.nn.Parameter(v.clone()) for k, v in init["params"].items()}
    variables = dict(f0["vars"])
    variables["max_2D_radius"] = torch.zeros(n_g).cuda()
    optimizer = d3.initialize_optimizer(params, variables)
    optimizer.load_state_dict(copy.deepcopy(init["opt"]))
    if lr_scale != 1.0:
        for g, b in zip(optimizer.param_groups, lr0):
            g["lr"] = b * lr_scale
    if adam:
        scale_adam(optimizer, f0["snap"]["opt"]["param_groups"], batch, adam)
    set_reference(variables, ref, is_fg)
    new_pts = ref["pts"] + j * (ref["pts"] - prev["pts"])
    new_rot = F.normalize(ref["rot"] + j * (ref["rot"] - prev["rot"]))
    params = update_params_and_optimizer({"means3D": new_pts, "unnorm_rotations": new_rot}, params, optimizer)
    return params, variables, optimizer


def run(seq, sched, frames, f0, out_path, save_dir=None):
    c = parse(sched)
    kind, P, n_iter, rel = c["kind"], c["P"], c["n_iter"], c["rel"]
    batch, lr_scale, adam = c.get("batch", 1), c.get("lr", 1.0), c.get("adam")
    wf = kind in ("wf", "wfr", "wfc", "wfcc", "wfcr")
    corr = kind in ("wfcc", "wfcr")
    alpha = c.get("alpha", 1.0)
    is_fg = f0["snap"]["params"]["seg_colors"][:, 0] > 0.5
    cc = fit_cc(f0, seq)
    # per frame: {"full": {step: full_snap}, "light": {step: light_snap}}; frame 0 is always final
    hist = {0: {"full": {n_iter: f0["snap"]}, "light": {n_iter: light_of(f0["snap"])}}}

    def light(frame, step):
        return hist[frame]["light"][n_iter if frame == 0 else min(step, n_iter)]

    results = [dict(evaluate(f0["snap"]["params"], load_views(seq, 0, "train"), load_views(seq, 0, "test"), cc),
                    frame=0)]
    for t in range(1, frames):
        random.seed(SEED * 1000 + t); torch.manual_seed(SEED * 1000 + t)
        views, test_views, todo = load_views(seq, t, "train"), load_views(seq, t, "test"), []
        if wf:
            init = hist[t - 1]["full"][n_iter if t == 1 else rel]
            ref = light(t - 1, rel)
            prev = light(t - 2, rel if kind in ("wfc", "wfcc", "wfcr") else 2 * rel) if t >= 2 else ref
            j = 1.0
        else:
            base = ((t - 1) // P) * P
            init = hist[base]["full"][n_iter]
            ref = light(base, n_iter)
            prev = light(base - 1, n_iter) if base >= 1 else ref
            j = float(t - base) if kind == "groupx" else 0.0

        params, variables, optimizer = start_frame(f0, init, ref, prev, j, lr_scale, adam, batch)

        hist[t] = {"full": {}, "light": {}}
        keep_light = {n_iter} | ({rel, min(2 * rel, n_iter)} if wf else set())
        t0 = time.time()
        for i in range(n_iter):
            if kind == "wfr" and i > 0 and i % REFRESH == 0 and t >= 2:
                set_reference(variables, light(t - 1, rel + i), is_fg)
            if batch == 1:
                loss, variables = d3.get_loss(params, d3.get_batch(todo, views), variables, False)
                loss.backward()
            else:
                for cur in random.sample(views, batch):   # `batch` different cameras; gradients accumulate before one step
                    loss, variables = d3.get_loss(params, cur, variables, False)
                    (loss / batch).backward()
            with torch.no_grad():
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            s = i + 1
            if s in keep_light or (kind == "wfr" and s % SNAP_EVERY == 0):
                hist[t]["light"][s] = light_snap(params)
            if s == n_iter or (wf and s == rel):
                hist[t]["full"][s] = full_snap(params, optimizer)
            if corr and t >= 2 and s == n_iter - rel:
                # t-1 has just finished in wall time (it started rel steps before t); t-2 finished earlier
                f1, p1 = light(t - 1, n_iter), light(t - 1, rel)
                f2, p2 = light(t - 2, n_iter), light(t - 2, rel)
                if kind == "wfcc":
                    with torch.no_grad():
                        params["means3D"] += alpha * (2 * (f1["pts"] - p1["pts"]) - (f2["pts"] - p2["pts"]))
                        params["unnorm_rotations"] += alpha * (2 * (f1["rot"] - p1["rot"]) - (f2["rot"] - p2["rot"]))
                        params["rgb_colors"] += alpha * (f1["col"] - p1["col"])
                set_reference(variables, f1, is_fg)
        torch.cuda.synchronize()
        ev = evaluate(params, views, test_views, cc)
        ev.update(frame=t, seconds=time.time() - t0)
        results.append(ev)
        if save_dir:
            np.savez(f"{save_dir}/{t:04d}.npz", **{k: params[k].detach().cpu().numpy()
                                                   for k in ("means3D", "unnorm_rotations", "rgb_colors")})
        for old in [f for f in hist if f < (t - 1 if wf else t - P - 1) and f != 0]:
            del hist[old]
        if t % 5 == 0 or t == frames - 1:
            m = np.mean([r["test_psnr"] for r in results[1:]])
            mc = np.mean([r["test_psnr_cc"] for r in results[1:]])
            print(f"[{seq} {sched}] t={t} test_psnr={ev['test_psnr']:.2f} mean={m:.3f} cc_mean={mc:.3f} "
                  f"{ev['seconds']:.0f}s", flush=True)
            json.dump({"seq": seq, "sched": sched, "frames_done": t + 1, "complete": t == frames - 1,
                       "per_frame": results}, open(out_path + ".tmp", "w"))
    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--sched", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _cc")
    ap.add_argument("--seed", type=int, default=1, help="seed for frames after the first; use a tag such as _cc_s2 with it")
    ap.add_argument("--save", action="store_true", help="save per-frame final parameters (about 14 MB per frame)")
    ap.add_argument("--regw", type=float, default=1.0,
                    help="scale the cross-frame regularizers (rigid, rot, iso) for frames after the first; "
                         "use a tag such as _cc_r0.25 with it")
    a = ap.parse_args()
    SEED = a.seed
    if a.regw != 1.0:
        # third_party/Dynamic3DGaussians stays unmodified: re-define get_loss with scaled weights in its own module
        import inspect
        src = inspect.getsource(d3.get_loss)
        old = "'rigid': 4.0, 'rot': 4.0, 'iso': 2.0"
        assert old in src, "Dynamic3DGS loss weights changed"
        r = a.regw
        exec(src.replace(old, f"'rigid': {4.0 * r}, 'rot': {4.0 * r}, 'iso': {2.0 * r}"), d3.__dict__)
        print(f"cross-frame regularizer weights x{r}", flush=True)
    META = {s: json.load(open(f"{DATA}/{a.seq}/{s}_meta.json")) for s in ("train", "test")}
    os.makedirs(f"{a.out}/{a.seq}", exist_ok=True)
    f0_path = f"{a.out}/{a.seq}/frame0.pt"
    if not os.path.exists(f0_path):
        train_first(a.seq, f0_path)
    for sched in a.sched:
        out_path = f"{a.out}/{a.seq}/{sched}_{a.frames}{a.tag}.json"
        if os.path.exists(out_path):
            print(f"skip {out_path}", flush=True); continue
        save_dir = f"{a.out}/{a.seq}/params_{sched}_{a.frames}" if a.save else None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        run(a.seq, sched, a.frames, torch.load(f0_path, weights_only=False), out_path, save_dir)
