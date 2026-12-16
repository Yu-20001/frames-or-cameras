"""Main result figure: frame throughput of each split at the two fixed quality targets.

Reads only figures/targets.json (written by target_outputs.py from the saved results); writes
figures/fig_main.pdf and figures/fig_main.json, the plotted values with the rows they come from.
Throughput is the inverse of the calibrated mean frame interval of the row shown in Table 3
(fastest qualifying timed setting of each split and GPU count). A row that misses the target is
drawn as "unmet", an untimed one as "--"; the single-GPU baseline of the video and target is the
dashed line (dotted when it is interpolated in quality or time between measured step counts).
"""

import json

from make_all import Inputs, plt, save_figure

SCENES = ("basketball", "juggle")
TARGETS = (("B", "target B"), ("A", "target A"))
SPLITS = (("camera", "Camera", "#0072B2", ""), ("frame", "Frame", "#D55E00", "//"),
          ("mixed", "Mixed", "#009E73", ".."))
GPUS = (4, 8)


def figure_data(scenes):
    """{scene: {target: {"baseline": {...}, "rows": {key: {...}}}}} of the plotted values."""
    result = {}
    for scene in SCENES:
        data = scenes.get(scene)
        if not data:
            continue
        result[scene] = {}
        for target, _ in TARGETS:
            found = data["targets"][target]
            baseline = found.get("baseline")
            entry = {"baseline": None, "rows": {}}
            if baseline:
                entry["baseline"] = {
                    "frame_s": baseline["frame_s"], "throughput": 1 / baseline["frame_s"],
                    "interpolated": bool(any(baseline.get("interpolated", {}).values())),
                    "kind": baseline["kind"], "cameras": baseline["cameras"],
                    "steps": baseline["steps"]}
            for split, *_ in SPLITS:
                for gpus in GPUS:
                    key = f"{split}{gpus}"
                    row = found["rows"].get(key)
                    if row is None:
                        entry["rows"][key] = {"status": "untimed"}
                        continue
                    interval = row["frame_s"]["mean"]
                    entry["rows"][key] = {
                        "status": "met" if row["met"] else "unmet",
                        "frame_s": interval, "throughput": 1 / interval,
                        "steps": row["steps"], "release": row.get("release"),
                        "cameras": row.get("cameras"), "groups": row.get("groups")}
            result[scene][target] = entry
    return result


def draw(ax, entry):
    width = 0.26
    top = 0.0
    for g, gpus in enumerate(GPUS):
        for s, (split, _, color, hatch) in enumerate(SPLITS):
            x = g + (s - 1) * width
            row = entry["rows"][f"{split}{gpus}"]
            if row["status"] == "met":
                ax.bar(x, row["throughput"], width * 0.92, color=color, hatch=hatch,
                       edgecolor="white", linewidth=0)
                top = max(top, row["throughput"])
            else:
                ax.text(x, 0.0, "unmet" if row["status"] == "unmet" else "untimed",
                        rotation=90, ha="center", va="bottom", fontsize=8, color=color)
    base = entry["baseline"]
    if base:
        ax.axhline(base["throughput"], color="#222222", linewidth=0.9,
                   linestyle=":" if base["interpolated"] else "--")
        top = max(top, base["throughput"])
    ax.set_ylim(0, top * 1.18 if top else 1)
    ax.set_xlim(-0.5, len(GPUS) - 0.5)
    ax.set_xticks(range(len(GPUS)))
    ax.set_xticklabels([str(g) for g in GPUS])
    ax.grid(axis="y", linewidth=0.5, alpha=0.28)
    ax.set_axisbelow(True)


def figure(out, data):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8,
                         "hatch.linewidth": 0.6}):
        fig, axes = plt.subplots(2, 2, figsize=(3.33, 3.1))
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.25, top=0.93, wspace=0.3,
                            hspace=0.55)
        for row, (target, title) in enumerate(TARGETS):
            for column, scene in enumerate(SCENES):
                ax = axes[row, column]
                entry = data.get(scene, {}).get(target)
                ax.set_title(f"{scene.capitalize()}, {title}", pad=2)
                if row == 1:
                    ax.set_xlabel("GPUs", labelpad=1)
                if entry is None:
                    ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                    continue
                draw(ax, entry)
                if column == 0:
                    ax.set_ylabel("Frames/s")
        handles = [*(Patch(facecolor=color, hatch=hatch, edgecolor="white", label=label)
                     for _, label, color, hatch in SPLITS),
                   Line2D([], [], color="#222222", linestyle="--", linewidth=0.9,
                          label="1 GPU"),
                   Line2D([], [], color="#222222", linestyle=":", linewidth=0.9,
                          label="1 GPU, interpolated")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=3,
                   frameon=False, columnspacing=0.8, handletextpad=0.4, handlelength=1.6)
        save_figure(fig, out)


# seconds per frame against held-out quality, for Section 6.2. Reads only figures/fig_targets.json
# (target_outputs.figure_data): the same points as the top row of the appendix figure fig_targets.pdf.
MARKERS = {"camera": ("#0072B2", "s"), "frame": ("#D55E00", "^"), "mixed": ("#009E73", "D")}


def quality_points(targets_fig):
    """{scene: [(series, gpus, seconds, held-out margin over the target-B threshold, dB)]}."""
    found = {}
    for scene in SCENES:
        entry = targets_fig.get(scene)
        if not entry:
            continue
        threshold = entry["thresholds"]["test_psnr_cc"]
        found[scene] = [(p["series"], p["gpus"], p["seconds"], p["test_psnr_cc"] - threshold)
                        for p in entry["points"]]
    return found


def quality_figure(out, found):
    from matplotlib.lines import Line2D
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6.5}):
        fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True)
        fig.subplots_adjust(left=0.17, right=0.99, bottom=0.37, top=0.91, wspace=0.08)
        for ax, scene in zip(axes, SCENES):
            ax.set_title(scene.capitalize(), pad=2)
            points = found.get(scene, [])
            if not points:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue
            ax.axhline(0, color="#B2182B", linestyle="--", linewidth=0.8)
            line = sorted((p for p in points if p[0] == "sequential"), key=lambda p: p[2])
            ax.plot([p[2] for p in line], [p[3] for p in line], color="#222222", marker="o",
                    markersize=2.5, linewidth=0.8)
            for series, gpus, seconds, margin in points:
                if series == "views":
                    ax.plot(seconds, margin, color="#222222", marker="x", markersize=4,
                            linestyle="none")
                elif series in MARKERS:
                    color, marker = MARKERS[series]
                    ax.plot(seconds, margin, color=color, marker=marker, markersize=4,
                            markerfacecolor=color if gpus == 8 else "white", linestyle="none",
                            zorder=3)
            ax.set_xscale("log")
            ax.set_xlabel("Seconds per frame (log)", labelpad=0)
            ax.grid(axis="y", linewidth=0.5, alpha=0.3)
        axes[0].set_ylabel("Held-out margin (dB)")
        handles = [Line2D([], [], color="#222222", marker="o", markersize=2.5, linewidth=0.8,
                          label="1 GPU, steps"),
                   Line2D([], [], color="#222222", marker="x", linestyle="none", markersize=4,
                          label="1 GPU, views"),
                   *(Line2D([], [], color=c, marker=m, linestyle="none", markersize=4,
                            label=name.capitalize()) for name, (c, m) in MARKERS.items()),
                   Line2D([], [], color="#B2182B", linestyle="--", linewidth=0.8,
                          label="target B")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, -0.01), ncol=3,
                   frameon=False, columnspacing=0.8, handletextpad=0.3, labelspacing=0.2)
        save_figure(fig, out)


def generate(out):
    inputs = Inputs()
    scenes = inputs.read(out / "figures/targets.json")
    data = figure_data(scenes)
    (out / "figures/fig_main.json").write_text(
        json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    figure(out / "figures/fig_main.pdf", data)
    quality_figure(out / "figures/fig_quality_time.pdf",
                   quality_points(inputs.read(out / "figures/fig_targets.json")))
    entry = inputs.manifest_entry()
    return {"figures/fig_main.json": entry, "figures/fig_main.pdf": entry,
            "figures/fig_quality_time.pdf": entry}
