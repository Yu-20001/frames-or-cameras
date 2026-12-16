#!/usr/bin/env python3
"""Pick held-out cameras and build the training source without them.

prepared/image_white has every camera (used for evaluation). prepared/train_src gets a transforms.json
without the held-out cameras plus symlinks to the frame folders and points3d.ply, so TaoGS never sees
the held-out views. Held-out cameras: n cameras evenly spaced in azimuth around the capture centre,
choosing the one closest to the median height at each azimuth.
usage: split.py PREPARED [n=4]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

prep = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
src = prep / "image_white"
tf = json.loads((src / "transforms.json").read_text())
frames = tf["frames"]
ids = np.array([int(Path(f["file_path"]).stem) for f in frames])
C = np.array([np.asarray(f["transform_matrix"])[:3, 3] for f in frames])
c0 = C.mean(0)
_, _, vt = np.linalg.svd(C - c0)
u, v, up = vt[0], vt[1], vt[2]
az = np.degrees(np.arctan2((C - c0) @ v, (C - c0) @ u)) % 360
h = (C - c0) @ up
held = []
for k in range(n):
    target = (360 / n) * k + 180 / n
    d = np.abs((az - target + 180) % 360 - 180)
    cand = np.argsort(d)[:6]                      # nearest in azimuth ...
    best = cand[np.argmin(np.abs(h[cand] - np.median(h)))]   # ... then closest to median height
    held.append(int(ids[best]))
held = sorted(set(held))
print("cameras", len(ids), "held out", held, "azimuths", [round(float(az[list(ids).index(i)])) for i in held])
(prep / "heldout.txt").write_text(" ".join(map(str, held)) + "\n")

out = prep / "train_src"
out.mkdir(exist_ok=True)
(out / "transforms.json").write_text(json.dumps(
    dict(tf, frames=[f for f in frames if int(Path(f["file_path"]).stem) not in held]), indent=2) + "\n")
for p in src.iterdir():
    if p.name == "transforms.json":
        continue
    link = out / p.name
    if not link.exists():
        os.symlink(os.path.relpath(p, out), link)
print("train_src cameras:", len(frames) - len(held))
