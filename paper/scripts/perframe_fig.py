"""Per-frame quality curves against the sequential schedule.

Single-GPU emulation results only, seed 1 unless noted. Run from the repo root:
    experiments/g0/.venv/bin/python paper/scripts/perframe_fig.py
Writes paper/figures/perframe_50.{pdf,png}, perframe_150.{pdf,png}, perframe_stats.txt.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "experiments/g0/results"
OUT = "paper/figures"
DELTA = 0.03
GRAY, BLUE, ORANGE, BAND = "#3a3a3a", "#257de0", "#f47230", "#d9d9d9"

# Camera split = the 8-GPU target-B setting of paper Table 1; frame split = 500/62 (the 150-frame check).
SETS = {
    "basketball": [("seq_50_cc", "Sequential, 2000 steps", GRAY, "-"),
                   ("b8N62_50_cc", "Camera split", BLUE, "-"),
                   ("wfcN500L62_50_cc", "Frame split, 500/62", ORANGE, "--")],
    "juggle": [("seq_50_cc", "Sequential, 2000 steps", GRAY, "-"),
               ("b8N31_50_cc", "Camera split", BLUE, "-"),
               ("wfcN500L62_50_cc", "Frame split, 500/62", ORANGE, "--")],
}
SEEDS = ["seqn500_50_cc", "seqn500_50_cc_s2", "seqn500_50_cc_s3"]
METRICS = [("test_psnr_cc", "Held-out PSNR (dB)"), ("test_ssim", "Held-out SSIM")]


def load(seq, name):
    with open(f"{R}/{seq}/{name}.json") as f:
        return {p["frame"]: p for p in json.load(f)["per_frame"]}


def slope(xs, ys):
    """OLS slope and a naive 95% interval (ignores autocorrelation between frames)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    res = [y - my - b * (x - mx) for x, y in zip(xs, ys)]
    se = math.sqrt(sum(r * r for r in res) / (n - 2) / sxx)
    return b, 1.96 * se


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ececec", linewidth=0.6)
    ax.tick_params(labelsize=7)


def seed_band(seq, frames, key):
    runs = [load(seq, s) for s in SEEDS]
    return [max(r[f][key] for r in runs) - min(r[f][key] for r in runs) for f in frames]


def fig50(stats):
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 7.4), sharex=True)
    for c, (seq, sets) in enumerate(SETS.items()):
        data = {n: load(seq, n) for n, *_ in sets}
        ref = data[sets[0][0]]
        frames = [f for f in sorted(ref) if f >= 1]
        for m, (key, label) in enumerate(METRICS):
            ab, df = axes[2 * m, c], axes[2 * m + 1, c]
            spread = seed_band(seq, frames, key)
            df.fill_between(frames, [-s for s in spread], spread, color=BAND, linewidth=0,
                            label="Seed spread, seq. 500 steps (3 seeds)")
            df.axhline(0, color=GRAY, linewidth=1)
            if key == "test_psnr_cc":
                df.axhline(-DELTA, color=GRAY, linewidth=0.8, linestyle=":", label=f"-δ = -{DELTA} dB")
            for name, lab, col, ls in sets:
                ys = [data[name][f][key] for f in frames]
                ab.plot(frames, ys, color=col, linestyle=ls, linewidth=1.6, label=lab)
                if name == sets[0][0]:
                    continue
                d = [data[name][f][key] - ref[f][key] for f in frames]
                df.plot(frames, d, color=col, linestyle=ls, linewidth=1.6, label=lab)
                b, ci = slope(frames, d)
                stats.append(f"{seq:10s} {lab:22s} {key:13s} mean {sum(d)/len(d):+.4f}  "
                             f"min {min(d):+.4f} (frame {frames[d.index(min(d))]})  "
                             f"slope/100 frames {100*b:+.4f} ± {100*ci:.4f}  "
                             f"mean 1-10 {sum(d[:10])/10:+.4f}  mean 40-49 {sum(d[-10:])/10:+.4f}")
            ab.set_ylabel(label, fontsize=8)
            df.set_ylabel("Minus sequential", fontsize=8)
            for ax in (ab, df):
                style(ax)
        axes[0, c].set_title(seq, fontsize=9)
        axes[-1, c].set_xlabel("Frame", fontsize=8)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    extra = [(h, l) for h, l in zip(h2, l2) if l not in l1]
    fig.legend(h1 + [h for h, _ in extra], l1 + [l for _, l in extra], loc="lower center",
               ncol=3, fontsize=7, frameon=False)
    fig.suptitle("Per-frame quality, frames 1-49, single-GPU emulation (seed 1)", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, "perframe_50")


def fig150(stats):
    seq = "basketball"
    ref, fr = load(seq, "seqn500_150_cc"), load(seq, "wfcN500L62_150_cc")
    frames = [f for f in sorted(ref) if f >= 1]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
    ax = axes[0]
    ax.plot(frames, [ref[f]["test_psnr_cc"] for f in frames], color=GRAY, linewidth=1.4,
            label="Sequential, 500 steps")
    ax.plot(frames, [fr[f]["test_psnr_cc"] for f in frames], color=ORANGE, linestyle="--",
            linewidth=1.4, label="Frame split, 500/62")
    ax.set_ylabel("Held-out PSNR (dB)", fontsize=8)
    for ax, (key, label) in zip(axes[1:], METRICS):
        d = [fr[f][key] - ref[f][key] for f in frames]
        ax.axhline(0, color=GRAY, linewidth=1)
        if key == "test_psnr_cc":
            ax.axhline(-DELTA, color=GRAY, linewidth=0.8, linestyle=":")
        ax.plot(frames, d, color=ORANGE, linestyle="--", linewidth=1.4)
        ax.set_ylabel(f"{label.split(' (')[0]}\nminus sequential", fontsize=8)
        b, ci = slope(frames, d)
        stats.append(f"basketball150 Frame split 500/62 vs seq 500 {key:13s} mean {sum(d)/len(d):+.4f}  "
                     f"min {min(d):+.4f} (frame {frames[d.index(min(d))]})  "
                     f"slope/100 frames {100*b:+.4f} ± {100*ci:.4f}")
    for ax in axes:
        style(ax)
    axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    axes[-1].set_xlabel("Frame", fontsize=8)
    fig.suptitle("basketball, 150 frames, single-GPU emulation; reference is sequential 500 steps "
                 "(no 2000-step 150-frame run)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "perframe_150")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    stats = ["# setting-minus-sequential per frame; slope interval is naive OLS 95% (frames are autocorrelated)"]
    fig50(stats)
    fig150(stats)
    with open(f"{OUT}/perframe_stats.txt", "w") as f:
        f.write("\n".join(stats) + "\n")
    print("\n".join(stats))
