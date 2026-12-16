"""The architecture figure and the scaling figures."""

import json

from matplotlib.patches import FancyBboxPatch, Rectangle

from make_all import ROOT, Inputs, display_path, plt, save_figure


SCENES = ("basketball", "juggle")
GPUS = (1, 2, 4, 8)
BLUE, BROWN, GREEN, ORANGE, GREY = "#0072B2", "#975200", "#009E73", "#D55E00", "#555555"
# The timing runs whose recorded buffer sizes label the architecture figure.
HANDOFF_RUN = "modal_20261125/bench8-c/basketball/ho_N500L62_w8_c_50_C-w8-L62.json"
REDUCE_RUN = "modal_20261125/bench8-t/basketball/dp_b8N62_shard_c_20_T-p8.json"


def communication(inputs, mgpu):
    packet = inputs.read(mgpu / HANDOFF_RUN).get("timing", {}).get("handoff_bytes")
    buffer = inputs.read(mgpu / REDUCE_RUN).get("timing", {}).get("grad_buffer_bytes")
    return {"handoff_bytes": packet, "grad_buffer_bytes": buffer,
            "paths": [display_path(mgpu / HANDOFF_RUN), display_path(mgpu / REDUCE_RUN)]}


def megabytes(value):
    return "?" if value is None else f"{value / 1e6:.0f} MB"


def box(ax, x, y, width, height, text="", face="#ffffff", edge="#333333", **style):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=0.7, **style))
    if text:
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", linespacing=1.05)


def arrow(ax, start, end, color="#222222", width=0.9, style="-|>"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(
        arrowstyle=style, color=color, linewidth=width, shrinkA=0, shrinkB=0, mutation_scale=7))


def frame_panel(ax, packet):
    ax.set_title("(a) Frame split (P workers)", loc="left")
    release, length, height, left = 1.8, 4.3, 0.75, 1.9
    ax.text(0.0, 7.95, "shaded: steps 1…L   hatched: L…N")
    for worker in range(3):
        y = 6.8 - 1.5 * worker
        x = left + release * worker
        ax.text(0.0, y + height / 2, f"GPU {worker}", va="center")
        ax.add_patch(Rectangle((x, y), release, height, facecolor="#f2d5b3", edgecolor="#333333",
                               linewidth=0.7))
        ax.add_patch(Rectangle((x + release, y), length - release, height, facecolor="#ffffff",
                               edgecolor="#333333", linewidth=0.7, hatch="///"))
        ax.text(x + release / 2, y + height / 2, ("t−1", "t", "t+1")[worker], ha="center",
                va="center")
        if worker < 2:
            arrow(ax, (x + release, y), (x + release, y - 0.75), ORANGE, 1.3)
    ax.text(left + release + 0.25, 6.43, f"step L: send {megabytes(packet)}", color=ORANGE,
            va="center")
    ax.text(0.0, 3.0, "packet once per frame; frame t starts")
    ax.text(0.0, 2.3, "from snapshots at the same step L:")
    ax.text(0.0, 1.35, r"$x_t^0 = x_{t-1}^L + (x_{t-1}^L - x_{t-2}^L)$")
    ax.text(0.0, 0.45, r"temporal target $x_{t-1}^L$, then fixed")


def camera_panel(ax, buffer):
    ax.set_title("(b) Camera split (P ranks, one frame)", loc="left")
    for rank, x in enumerate((0.05, 3.4, 6.95)):
        name = ("0", "1", "P−1")[rank]
        ax.text(x + 1.5, 7.95, f"rank {name}", ha="center")
        box(ax, x, 5.9, 3.0, 1.75, f"camera\n$v_{{{name}}}$:\nimage loss", "#d9e7f2")
        box(ax, x, 3.95, 3.0, 1.75, f"regulari-\nzer rows,\nshard {name}", "#f7c682")
        arrow(ax, (x + 1.5, 3.95), (x + 1.5, 3.3))
        arrow(ax, (x + 1.5, 2.15), (x + 1.5, 1.6))
    ax.text(6.67, 6.7, "…", ha="center")
    box(ax, 0.05, 2.15, 9.9, 1.15,
        f"gradient all-reduce: {megabytes(buffer)}, every step", "#92a7bb")
    box(ax, 0.05, 0.25, 9.9, 1.35, "same Adam step on every replica;\nafter N steps, next frame",
        "#eeeeee")


def mixed_panel(ax, packet, buffer):
    ax.set_title("(c) Mixed F×B (here 2×2)", loc="left")
    for group, y in enumerate((5.25, 1.15)):
        box(ax, 0.05, y, 9.9, 3.05, face="#f6f6f6", edge="#777777", linestyle="--")
        ax.text(0.3, y + 2.55, f"group {group}: frame {('t−1', 't')[group]}")
        for rank, x in enumerate((0.35, 6.05)):
            box(ax, x, y + 0.9, 3.6, 1.4, f"camera +\nshard {rank}", "#d9e7f2")
        arrow(ax, (3.95, y + 1.6), (6.05, y + 1.6), GREY, 0.9, "<|-|>")
        ax.text(5.0, y + 0.43, f"all-reduce {megabytes(buffer)} each step",
                ha="center", va="center")
    for x in (2.15, 7.85):
        arrow(ax, (2.15, 5.25), (x, 4.2), ORANGE, 1.3)
    ax.text(5.75, 4.82, f"step L: {megabytes(packet)}", color=ORANGE, va="center")
    ax.text(0.05, 0.45, "group leader sends to every rank")


def architecture(out, sizes):
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
        fig.subplots_adjust(left=0.006, right=0.994, bottom=0.01, top=0.92, wspace=0.07)
        for ax in axes:
            ax.set(xlim=(-0.05, 10.05), ylim=(0, 8.5))
            ax.axis("off")
        frame_panel(axes[0], sizes["handoff_bytes"])
        camera_panel(axes[1], sizes["grad_buffer_bytes"])
        mixed_panel(axes[2], sizes["handoff_bytes"], sizes["grad_buffer_bytes"])
        save_figure(fig, out)


def stat(entry, key):
    value = entry and entry["stats"].get(key)
    return value["mean"] if value else None


def scaling_data(summary, speedups, entries, fixed_work=None):
    """Strong scaling at matched quality, and the fixed-work-per-GPU camera runs."""
    result = {"strong": {}, "weak": {}, "repeated_points": {}, "fixed_work": fixed_work or {}}
    for scene in SCENES:
        strong = {}
        for split in ("Camera", "Frame"):
            points = {}
            job = "T-p2" if split == "Camera" else "C-w2-L250"
            for row in speedups["rows"]:
                if row["scene"] == scene and row["job"] == job:
                    points["2"] = {eps: row["test"][eps]["speedup_calibrated"]
                                   for eps in ("0.03", "0.10")}
            for e in entries:
                if e["scene"] == scene.capitalize() and e["split"] == split:
                    values = e["ratios_calibrated"]
                    points[str(e["gpus"])] = {eps: values[i] and values[i]["mean"]
                                              for eps, i in (("0.03", 1), ("0.10", 3))}
            strong[split] = points
        result["strong"][scene] = strong
        result["repeated_points"][scene] = sorted(
            {str(e["gpus"]) for e in entries
             if e["scene"] == scene.capitalize() and e.get("repeated")})
        jobs = {e["job"]: e for e in summary.get("scenes", {}).get(scene, {}).get("settings", [])}
        base = jobs.get("T-p1")
        weak = {}
        for gpus in GPUS:
            entry = jobs.get(f"T-p{gpus}")
            if not entry or not base:
                continue
            row = {}
            for kind, key in (("calibrated", "frame_mean_s"), ("raw", "raw_frame_mean_s")):
                one, many = stat(base, key), stat(entry, key)
                row[f"interval_s_{kind}"] = many
                row[f"efficiency_{kind}"] = one / many if one and many else None
            batch = stat(jobs.get(f"E-p1-v{gpus}"), "frame_s")
            if gpus > 1:
                row["same_batch_one_gpu_s"] = batch
                many = row["interval_s_calibrated"]
                row["same_batch_speedup"] = batch / many if batch and many else None
                row["same_batch_efficiency"] = (row["same_batch_speedup"] / gpus
                                                if row["same_batch_speedup"] else None)
            row["paths"] = [m["path"] for m in entry["measurements"]]
            weak[str(gpus)] = row
        result["weak"][scene] = weak
    return result


def line(ax, points, **style):
    present = [(x, y) for x, y in points if y is not None]
    if present:
        ax.plot(*zip(*present), **style)


def same_baselines(points, repeated):
    """Split strong-scaling points where the baselines change, so no line joins the two sets.

    The longest set comes first.
    """
    runs = []
    for x, y in points:
        flag = str(x) in repeated
        if not runs or runs[-1][0] != flag:
            runs.append((flag, []))
        runs[-1][1].append((x, y))
    return sorted((run for _, run in runs), key=len, reverse=True)


def gpu_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("GPUs", labelpad=1)
    ax.grid(axis="y", linewidth=0.5, alpha=0.3)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()


def scaling(out, data):
    """Weak scaling of the camera split and its equal-work efficiency."""
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(3.33, 2.0))
        fig.subplots_adjust(left=0.1, right=0.97, bottom=0.42, top=0.9, wspace=0.3)
        for scene, color, marker in (("basketball", GREEN, "o"), ("juggle", ORANGE, "D")):
            weak = data["weak"][scene]
            for kind, style, face in (("calibrated", "-", color), ("raw", "--", "white")):
                line(axes[0], [(p, 100 * weak[str(p)][f"efficiency_{kind}"]
                                if weak.get(str(p), {}).get(f"efficiency_{kind}") else None)
                               for p in GPUS], color=color, linestyle=style, marker=marker,
                     markerfacecolor=face, markersize=4, linewidth=1,
                     label=f"{scene}, {kind}")
            line(axes[1], [(p, 100 * weak[str(p)]["same_batch_efficiency"]
                            if weak.get(str(p), {}).get("same_batch_efficiency") else None)
                           for p in GPUS[1:]], color=color, marker=marker, markersize=4,
                 linewidth=1, label=scene)
            repeated = data["fixed_work"].get(scene, {})
            line(axes[1], [(int(p), 100 * v["efficiency"]["mean"])
                           for p, v in sorted(repeated.items(), key=lambda kv: int(kv[0]))],
                 color=color, marker="*", markersize=8, linestyle="none",
                 label=f"{scene}, repeated")
        for ax, title, ticks in zip(axes, ("Weak efficiency (%)", "Equal-work eff. (%)"),
                                    (GPUS, GPUS[1:])):
            ax.axhline(100, color=GREY, linestyle=":", linewidth=0.9)
            ax.set(title=title, ylim=(0, 125))
            gpu_axis(ax, ticks)
        handles, labels = axes[0].get_legend_handles_labels()
        for handle, label in zip(*axes[1].get_legend_handles_labels()):
            if label.endswith("repeated"):
                handles.append(handle)
                labels.append(label)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                   frameon=False, columnspacing=0.8, handlelength=2.2, labelspacing=0.25)
        save_figure(fig, out)


def tolerance_scaling(out, data):
    """Speedup against GPUs when every row has its own baseline within epsilon of its quality."""
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.4))
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.36, top=0.91, wspace=0.22)
        for ax, scene in zip(axes, SCENES):
            ax.plot((2, 4, 8), (2, 4, 8), ":", color=GREY, linewidth=0.9, label="Ideal")
            for split, color, marker in (("Camera", BLUE, "s"), ("Frame", BROWN, "^")):
                for eps, style, face in (("0.03", "-", color), ("0.10", "--", "white")):
                    points = [(p, data["strong"][scene][split].get(str(p), {}).get(eps))
                              for p in (2, 4, 8)]
                    look = dict(color=color, marker=marker, markerfacecolor=face, markersize=4,
                                linewidth=1)
                    for index, run in enumerate(same_baselines(points,
                                                               data["repeated_points"][scene])):
                        line(ax, run, linestyle=style,
                             label=f"{split}, ε={eps}" if index == 0 else None, **look)
            ax.set(title=scene.capitalize(), ylim=(0, 8.3), yticks=(0, 2, 4, 6, 8))
            gpu_axis(ax, (2, 4, 8))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   frameon=False, columnspacing=0.8, handlelength=2.2)
        save_figure(fig, out)


def generate(out, mgpu):
    manifest = {}
    inputs = Inputs()
    sizes = communication(inputs, mgpu)
    architecture(out / "figures/fig_architecture.pdf", sizes)
    (out / "figures/architecture.json").write_text(json.dumps(sizes, indent=2) + "\n",
                                                   encoding="utf-8")
    for name in ("figures/fig_architecture.pdf", "figures/architecture.json"):
        manifest[name] = inputs.manifest_entry()
    inputs = Inputs()
    summary, speedups, rows = (inputs.read(out / "figures" / f"{name}.json") for name in (
        "mgpu_summary", "tab_mgpu_test_speedup", "tab_main_rows"))
    data = scaling_data(summary, speedups, rows["rows"],
                        rows.get("repeated", {}).get("fixed_work"))
    scaling(out / "figures/fig_scaling.pdf", data)
    tolerance_scaling(out / "figures/fig_tolerance_scaling.pdf", data)
    (out / "figures/scaling.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name in ("figures/fig_scaling.pdf", "figures/fig_tolerance_scaling.pdf",
                 "figures/scaling.json"):
        manifest[name] = inputs.manifest_entry()
    return manifest
