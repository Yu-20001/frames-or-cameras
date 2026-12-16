#!/usr/bin/env python3
"""Held-out evaluation of a TaoGS run.

Renders the appearance checkpoints of frames [frame_st, frame_ed) at the held-out cameras with the
TaoGS's own render.py (read-only use; output goes under this folder), then computes per frame:
  psnr     full image (white background included, so it is inflated)
  psnr_fg  only pixels where GT or render is foreground (any channel < 250, the same rule TaoGS uses)
  ssim     11x11 Gaussian SSIM on the full image
Writes <out>/metrics.json. Usage:
  eval_taogs.py --run RUN --source PREPARED/image_white --frames FS FE --cams 3 23 43 63 --out DIR
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TAOGS = Path(os.environ.get("TAOGS_ROOT") or Path(__file__).resolve().parent / "third_party" / "TaoGS").resolve()


def load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).cuda()


def gauss_window(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous().cuda()


def ssim(a, b, w):
    a, b = a[None], b[None]
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s_aa = F.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean().item()


def psnr(mse):
    return float(-10 * np.log10(max(mse, 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True, help="prepared image_white with ALL cameras")
    ap.add_argument("--frames", type=int, nargs=2, required=True)
    ap.add_argument("--cams", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", default="appearance")
    a = ap.parse_args()
    a.run, a.source, a.out = a.run.resolve(), a.source.resolve(), a.out.resolve()
    rdir = a.out / "render_out"
    if not (rdir / "manifest.json").exists():
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([str(TAOGS / ".venv/bin/python"), str(TAOGS / "render.py"), "-s", str(a.source),
                        "-m", str(a.run), "--stage", a.stage, "--frame_st", str(a.frames[0]),
                        "--frame_ed", str(a.frames[1]), "--camera_ids", *map(str, a.cams),
                        "--output_dir", str(rdir)], check=True, cwd=str(TAOGS), env=env)
    w = gauss_window()
    per_frame = []
    with torch.no_grad():
        for t in range(*a.frames):
            rows = []
            for c in a.cams:
                r, g = load(rdir / "render" / f"{t}_{c}.png"), load(rdir / "gt" / f"{t}_{c}.png")
                fg = ((g < 250 / 255).any(0) | (r < 250 / 255).any(0))
                d2 = ((r - g) ** 2)
                rows.append(dict(cam=c, psnr=psnr(d2.mean().item()),
                                 psnr_fg=psnr(d2[:, fg].mean().item()) if fg.any() else float("nan"),
                                 ssim=ssim(r, g, w), fg_frac=fg.float().mean().item()))
            per_frame.append(dict(frame=t, **{k: float(np.mean([x[k] for x in rows])) for k in ("psnr", "psnr_fg", "ssim")},
                                  cams=rows))
    res = dict(run=str(a.run), stage=a.stage, cams=a.cams, frames=a.frames, per_frame=per_frame,
               mean_after_first={k: float(np.mean([f[k] for f in per_frame[1:]])) for k in ("psnr", "psnr_fg", "ssim")})
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mean_after_first"]))


if __name__ == "__main__":
    main()
