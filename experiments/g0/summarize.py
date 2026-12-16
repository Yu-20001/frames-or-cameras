"""Mean metrics over frames 1.. for every finished run, and the gap to the sequential run.

Columns: raw test PSNR, colour-corrected test PSNR (older runs lack it),
train PSNR, SSIM, worst frame. Runs tagged _cc are compared with seq_50_cc, the others with seq_50.
"""
import glob, json, os, sys
import numpy as np
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
for seqdir in sorted(glob.glob(f"{root}/*/")):
    rows = {}
    for f in glob.glob(f"{seqdir}/*.json"):
        d = json.load(open(f))
        if "per_frame" not in d: continue
        pf = d["per_frame"][1:]
        g = lambda k: float(np.mean([r[k] for r in pf])) if k in pf[0] else float("nan")
        rows[os.path.basename(f)[:-5]] = dict(test=g("test_psnr"), cc=g("test_psnr_cc"), train=g("train_psnr"),
                                              ssim=g("test_ssim"), worst=min(r["test_psnr"] for r in pf), n=len(pf))
    if not rows: continue
    print(os.path.basename(seqdir.rstrip("/")))
    for k, v in sorted(rows.items(), key=lambda kv: (kv[0].endswith("_cc"), -kv[1]["train"])):
        b = rows.get("seq_50_cc" if k.endswith("_cc") else "seq_50")
        d = (lambda m: f"{v[m]-b[m]:+.3f}" if b and b[m] == b[m] and v[m] == v[m] else "   n/a")
        print(f"  {k:18s} test {v['test']:.3f} ({d('test')})  cc {v['cc']:.3f} ({d('cc')})  train {v['train']:.3f} ({d('train')})"
              f"  SSIM {v['ssim']:.4f}  worst {v['worst']:.2f}  n={v['n']}")
