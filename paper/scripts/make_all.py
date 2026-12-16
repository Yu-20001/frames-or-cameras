"""Generate the paper's figures and tables from saved experiment results."""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter


PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
SCENES = ("basketball", "juggle", "football", "tennis")
QUALITY_METRICS = ("test_psnr_cc", "train_psnr")
QUALITY_ROWS = ("seqn500", "seqn62", "group8", "wfcN500L62", "b8N62")
SEED_ROWS = ("seqn500", "seqn62", "wfcN500L62", "b8N62")
FRAME_RUNS = ("seqn500", "wfcN500L62", "b8N62", "group8")
SPLITS = {
    "wfcN500L62": (62, "#D55E00", "^"),
    "wfcN250L31": (31, "#D55E00", "v"),
    "b8N62": (62, "#0072B2", "s"),
    "b8N31": (31, "#0072B2", "D"),
    "group8": (250, "#009E73", "P"),
}
STEP_PARTS = (
    ("Render", "#56B4E9", "", ("render_colour", "render_seg")),
    ("Image loss", "#E69F00", "//", ("loss_colour", "loss_seg")),
    ("Regularizer forward", "#009E73", "", ("regularisers",)),
    ("Image backward", "#0072B2", "..", ("backward_colour", "backward_seg")),
    ("Regularizer backward", "#D55E00", "\\\\", ("backward_regularisers",)),
    ("Adam", "#CC79A7", "xx", ("adam",)),
)

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
})


def g0_run(root, scene, schedule, seed=""):
    return root / scene / f"{schedule}_50_cc{seed}.json"


def display_path(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


class Inputs:
    """Record which requested files were present for one output."""

    def __init__(self):
        self.used = set()
        self.missing = set()

    def read(self, path):
        name = display_path(path)
        try:
            with path.open(encoding="utf-8") as data:
                result = json.load(data)
        except FileNotFoundError:
            if name not in self.missing:
                print(f"Warning: missing {name}")
            self.missing.add(name)
            return {}
        self.used.add(name)
        return result

    def manifest_entry(self):
        return {"inputs": sorted(self.used), "missing": sorted(self.missing)}


def mean_metric(result, metric):
    frames = [row for row in result.get("per_frame", []) if row["frame"] > 0]
    if frames and all(row.get(metric) is not None for row in frames):
        return float(np.mean([row[metric] for row in frames]))
    return None


def save_figure(fig, out):
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def quality_vs_steps(out, inputs, g0):
    fig, axes = plt.subplots(2, 4, figsize=(7, 3.5), sharex=True)
    fig.subplots_adjust(left=0.093, right=0.985, bottom=0.28, top=0.92,
                        wspace=0.36, hspace=0.18)
    sequential = Line2D([], [], color="#252525", marker="o", markersize=3,
                        linewidth=1.1, label="Sequential")
    handles = [sequential]
    for name, (_, color, marker) in SPLITS.items():
        handles.append(Line2D([], [], color=color, marker=marker, markersize=5,
                              markerfacecolor="none" if name.startswith("b") else color,
                              linestyle="none", label=name))

    for column, scene in enumerate(SCENES):
        # Discover additional budgets without mixing frame counts, seeds, or regularizer settings.
        budgets = {2000: "seq"}
        for path in (g0 / scene).glob("seqn*_50_cc.json"):
            match = re.fullmatch(r"seqn([1-9]\d*)_50_cc\.json", path.name)
            if match:
                budgets[int(match[1])] = f"seqn{match[1]}"
        seq_steps = sorted(budgets)
        seq_results = [inputs.read(g0_run(g0, scene, budgets[step])) for step in seq_steps]
        split_results = {name: inputs.read(g0_run(g0, scene, name)) for name in SPLITS}

        axes[0, column].set_title(scene.capitalize())
        for row, metric in enumerate(QUALITY_METRICS):
            ax = axes[row, column]
            points = [mean_metric(result, metric) for result in seq_results]
            ax.plot(seq_steps, points, color=sequential.get_color(), marker="o",
                    markersize=3, linewidth=1.1)
            split_points = {name: mean_metric(result, metric)
                            for name, result in split_results.items()}
            for name, (steps, color, marker) in SPLITS.items():
                value = split_points[name]
                if value is not None:
                    ax.plot(steps, value, color=color, marker=marker,
                            markerfacecolor="none" if name.startswith("b") else color,
                            markersize=5, linestyle="none")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([30, 100, 300, 1000]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(y=0.09)
            ax.grid(axis="y", linewidth=0.5, alpha=0.28)
            if all(value is None for value in [*points, *split_points.values()]):
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    # Retain the labeled tick range even if some or all of the short runs are absent.
    axes[0, 0].set_xlim(min(28, axes[0, 0].get_xlim()[0]), max(2200, axes[0, 0].get_xlim()[1]))
    axes[0, 0].set_ylabel("Held-out CC PSNR (dB)")
    axes[1, 0].set_ylabel("Training PSNR (dB)")
    fig.text(0.539, 0.165, "Critical-path steps per frame", ha="center")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.04),
               ncol=6, frameon=False, columnspacing=1.1, handletextpad=0.4)
    save_figure(fig, out)


def step_breakdown(out, inputs, g0):
    fig, ax = plt.subplots(figsize=(3.33, 2.12))
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.54, top=0.94)
    handles = [
        Patch(facecolor=color, edgecolor="#333333", linewidth=0.45,
              hatch=hatch, label=label)
        for label, color, hatch, _ in STEP_PARTS
    ]
    for row, scene in enumerate(SCENES[:2]):
        parts = inputs.read(g0 / scene / "profile_step.json").get("segmented_ms", {})
        if not all(key in parts for _, _, _, keys in STEP_PARTS for key in keys):
            ax.text(0.02, row, "No data", transform=ax.get_yaxis_transform(), va="center")
            continue
        left = 0
        for (_, color, hatch, keys) in STEP_PARTS:
            width = sum(parts[key] for key in keys)
            ax.barh(row, width, left=left, color=color, edgecolor="#333333",
                    linewidth=0.45, hatch=hatch, height=0.56)
            left += width
    ax.set_yticks(range(2), [scene.capitalize() for scene in SCENES[:2]])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("Time per step (ms)")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", linewidth=0.5, alpha=0.28)
    ax.set_axisbelow(True)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, frameon=False, handlelength=1.5)
    save_figure(fig, out)


def per_frame(out, inputs, g0):
    styles = ("-", "--", "-.", ":")
    fig, ax = plt.subplots(figsize=(3.33, 2.48))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.31, top=0.97)
    handles = []
    for schedule, linestyle in zip(FRAME_RUNS, styles):
        color = SPLITS[schedule][1] if schedule in SPLITS else "#252525"
        style = dict(color=color, linestyle=linestyle, linewidth=1.05, label=schedule)
        frames = inputs.read(g0_run(g0, "basketball", schedule)).get("per_frame", [])
        if frames:
            ax.plot([row["frame"] for row in frames],
                    [row.get("test_psnr_cc") for row in frames], **style)
        handles.append(Line2D([], [], **style))
    if not ax.has_data():
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
    ax.set_xlim(0, 49)
    ax.set_xlabel("Basketball frame")
    ax.set_ylabel("Held-out CC PSNR (dB)")
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="y", linewidth=0.5, alpha=0.28)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, frameon=False)
    save_figure(fig, out)


def decimal(value, signed=False):
    if value is None:
        return "--"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def table(out, columns, headings, rows):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule"]
    lines.extend(" & ".join(heading) + r" \\" for heading in headings)
    lines.append(r"\midrule")
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def quality_table(out, inputs, g0):
    rows = []
    for schedule in QUALITY_ROWS:
        row = [schedule]
        for scene in SCENES:
            result = inputs.read(g0_run(g0, scene, schedule))
            test, train = [mean_metric(result, metric) for metric in QUALITY_METRICS]
            row.append("--" if test is None and train is None
                       else f"{decimal(test)} / {decimal(train)}")
        rows.append(row)
    table(out, "lcccc", [["Schedule", *(scene.capitalize() for scene in SCENES)]], rows)


def seed_table(out, inputs, g0):
    rows = []
    for schedule in SEED_ROWS:
        values = [
            mean_metric(inputs.read(g0_run(g0, "basketball", schedule, seed)), "test_psnr_cc")
            for seed in ("", "_s2", "_s3")
        ]
        cell = "--"
        if all(value is not None for value in values):
            cell = rf"\({np.mean(values):.2f} \pm {np.std(values, ddof=1):.2f}\)"
        rows.append([schedule, cell])
    table(out, "lc", [["Schedule", "Held-out CC PSNR (dB)"]], rows)


def taogs_table(out, inputs, low_motion, high_motion):
    runs = ((10_000, "base"), (2500, "app2500"), (625, "app625"))
    rows = []
    for label, root in (("Low motion", low_motion), ("High motion", high_motion)):
        values = [mean_metric(inputs.read(root / f"{name}_heldout.json"), "psnr_fg")
                  for _, name in runs]
        baseline = values[0]
        for (steps, _), value in zip(runs, values):
            delta = value - baseline if value is not None and baseline is not None else None
            rows.append([label, f"{steps:,}", decimal(value), decimal(delta, signed=True)])
    table(out, "lrrr", [["Segment", "Steps", "FG PSNR", r"$\Delta$ (dB)"]], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g0-results", type=Path, default=ROOT / "experiments/g0/results")
    parser.add_argument("--mgpu-results", type=Path, default=ROOT / "experiments/mgpu/results")
    parser.add_argument("--taogs-results", type=Path, default=ROOT / "experiments/taogs/results",
                        help="low-motion result directory (high motion uses its _160 sibling)")
    parser.add_argument("--out", type=Path, default=PAPER,
                        help="output root for figures/ and tables/")
    args = parser.parse_args()
    low_motion = args.taogs_results.resolve()
    high_motion = low_motion.with_name(low_motion.name + "_160")

    outputs = (
        ("figures/fig_quality_vs_steps.pdf", quality_vs_steps, (args.g0_results,)),
        ("figures/fig_step_breakdown.pdf", step_breakdown, (args.g0_results,)),
        ("figures/fig_per_frame.pdf", per_frame, (args.g0_results,)),
        ("tables/tab_quality.tex", quality_table, (args.g0_results,)),
        ("tables/tab_seeds.tex", seed_table, (args.g0_results,)),
        ("tables/tab_taogs.tex", taogs_table, (low_motion, high_motion)),
    )
    manifest = {}
    for name, generate, roots in outputs:
        dest = args.out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        inputs = Inputs()
        generate(dest, inputs, *roots)
        manifest[name] = inputs.manifest_entry()
    import cost_model
    import mgpu_figs
    import new_figs
    import paper_tables
    import target_outputs

    manifest.update(mgpu_figs.generate(
        args.out, args.mgpu_results.resolve(), args.g0_results.resolve()))
    manifest.update(cost_model.generate(args.out, args.g0_results.resolve()))
    manifest.update(paper_tables.generate(
        args.out, args.g0_results.resolve(), args.mgpu_results.resolve(), low_motion))
    manifest.update(new_figs.generate(args.out, args.mgpu_results.resolve()))
    manifest.update(target_outputs.generate(
        args.out, args.mgpu_results.resolve(), args.g0_results.resolve()))
    import main_fig
    manifest.update(main_fig.generate(args.out))
    import body_numbers  # reads figures/*.json written above
    manifest.update(body_numbers.generate(args.out, args.g0_results.resolve()))
    (args.out / "figures/MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(manifest)} outputs with figures/MANIFEST.json")


if __name__ == "__main__":
    main()
