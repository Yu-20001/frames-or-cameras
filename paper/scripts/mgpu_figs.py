"""Analyze calibrated multi-GPU benchmarks and generate paper artifacts."""

import json
import math
import re
from collections import defaultdict
from statistics import mean, median

from make_all import Inputs, decimal, display_path, plt, save_figure, table


GPU_COUNTS = (1, 2, 4, 8)
REGULARIZERS = ("replicate", "rank0", "shard")
MODES = ("eager", "compile")
METRICS = ("train_psnr", "test_psnr_cc")
SEGMENTS = ("image_fwd", "reg_fwd", "backward", "pack", "allreduce", "unpack", "adam")
STYLES = {
    "Single GPU": ("#222222", "-", "o"),
    "Camera parallel (incl. loading)": ("#0072B2", "--", "s"),
    "Frame parallel": ("#975200", "-.", "^"),
    "Frame variants": ("#975200", "none", "x"),
    "Ideal": ("#555555", ":", None),
}


def frames_mean(result, metric, last=None):
    values = [
        row.get(metric) for row in result.get("per_frame", [])
        if row["frame"] > 0 and (last is None or row["frame"] <= last)
    ]
    if values and all(value is not None for value in values):
        return mean(values)
    return None


def equivalent_steps(curve, target):
    """Invert the piecewise linear curve in log(steps), using the first crossing."""
    points = sorted((point["steps"], point["train_psnr"]) for point in curve
                    if point["train_psnr"] is not None)
    if target is None or not points:
        return None
    for (lo, a), (hi, b) in zip(points, points[1:]):
        if target == a:
            return lo
        if min(a, b) <= target <= max(a, b):
            if target == b:
                return hi
            return lo * math.exp(math.log(hi / lo) * (target - a) / (b - a))
    return points[-1][0] if target == points[-1][1] else None


def normalize_time(value, calibration, reference):
    if value is None or not calibration or not reference:
        return None
    return value / calibration * reference


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"mean": mean(values), "min": min(values), "max": max(values), "n": len(values)}


def complete(inputs, path):
    result = inputs.read(path)
    if result.get("complete") is True:
        return result
    if result:
        inputs.missing.add(f"{display_path(path)} (incomplete)")
    return {}


def curve_for(inputs, g0, scene, reference):
    folder = g0 / scene
    paths = {2000: folder / "seq_50_cc.json"}
    for path in folder.glob("seqn*_50_cc.json"):
        match = re.fullmatch(r"seqn([1-9]\d*)_50_cc\.json", path.name)
        if match:
            paths[int(match[1])] = path
    curve = []
    for steps, path in sorted(paths.items()):
        result = complete(inputs, path)
        if result:
            curve.append({
                "steps": steps,
                "frame_s": normalize_time(steps / 1000, 1, reference),
                **{metric: frames_mean(result, metric, last=49) for metric in METRICS},
                "path": display_path(path),
            })
    return curve


def load_calibrations(inputs, runs):
    by_run = defaultdict(list)
    by_scene = defaultdict(list)
    for run in runs:
        for path in sorted((run / "calibration").rglob("dp_*calib*.json")):
            result = complete(inputs, path)
            ms = result.get("timing", {}).get("ms_per_step")
            if ms is None or ms <= 0 or result.get("config", {}).get("ranks", 1) != 1:
                continue
            scene = result.get("seq", path.parent.name)
            calibration = {"path": display_path(path), "ms_per_step": ms,
                           "gpu_models": gpu_models(result.get("config", {}))}
            by_run[run, scene].append(calibration)
            by_scene[scene].append(calibration)
    return by_run, by_scene


def gpu_models(config):
    names = config.get("gpu_names", [])
    compact = [re.sub(r".*A100.*?(40|80)GB.*", r"A100-\1GB", name) for name in names]
    return sorted(set(compact))


def result_settings(path, result):
    config = result["config"]
    kind = path.name.split("_", 1)[0]
    job = path.stem.rsplit("_", 1)[-1]
    if kind == "dp":
        cameras, steps = map(int, re.match(r"dp_b(\d+)N(\d+)", path.name).groups())
        gpus = config["ranks"]
        release = None
    else:
        gpus, steps = config["workers"], config["N"]
        release = config["L"] if kind == "ho" else None
        cameras = 1
    return {
        "job": job, "kind": kind, "gpus": gpus, "steps": steps,
        "cameras": cameras, "release": release, "frames": result["frames_done"],
        "mode": "compile" if config.get("compile") else "eager",
        "regularizer": config.get("reg"), "adam": config.get("adam"),
        "eval": config.get("eval"), "profile": bool(config.get("profile")),
        "prefetch": config.get("prefetch"),
    }


def quality_for(inputs, g0, run, path, result, scene, settings):
    if camera_series(settings):
        return dict.fromkeys(METRICS), {}
    quality = {metric: frames_mean(result, metric) for metric in METRICS}
    sources = {metric: {"kind": "measured", "path": display_path(path)}
               for metric, value in quality.items() if value is not None}
    if settings["kind"] == "ho":
        name = f"quality_{settings['job']}.json"
        sidecars = [folder / name for folder in (path.parent, run)]
        expected = set(range(1, settings["frames"]))
        for sidecar in sidecars:
            if not sidecar.is_file():
                continue
            extra = inputs.read(sidecar)
            # Legacy NPZ evaluations have no completion flag. Require all trained frames.
            frames = [row["frame"] for row in extra.get("per_frame", []) if row["frame"] > 0]
            if (extra.get("complete", True) is not True or extra.get("seq", scene) != scene
                    or set(frames) != expected or len(frames) != len(expected)):
                inputs.missing.add(f"{display_path(sidecar)} (incomplete or mismatched quality)")
                continue
            for metric in METRICS:
                value = frames_mean(extra, metric)
                if value is not None:
                    quality[metric] = value
                    sources[metric] = {"kind": "measured", "path": display_path(sidecar)}
            if all(value is not None for value in quality.values()):
                break

        if settings["eval"] == "none" and any(value is None for value in quality.values()):
            simulation = g0 / scene / f"wfcN{settings['steps']}L{settings['release']}_50_cc.json"
            simulated = complete(inputs, simulation)
            for metric in METRICS:
                if quality[metric] is None:
                    quality[metric] = frames_mean(simulated, metric, last=49)
                    if quality[metric] is not None:
                        sources[metric] = {"kind": "simulated", "path": display_path(simulation)}

    if settings["kind"] == "seq" and any(value is None for value in quality.values()):
        simulation = g0 / scene / f"seqn{settings['steps']}_50_cc.json"
        simulated = complete(inputs, simulation)
        for metric in METRICS:
            if quality[metric] is None:
                quality[metric] = frames_mean(simulated, metric, last=49)
                if quality[metric] is not None:
                    sources[metric] = {"kind": "simulated", "path": display_path(simulation)}

    if settings["kind"] in ("dp", "ho", "seq"):
        for metric, value in quality.items():
            if value is None:
                inputs.missing.add(f"{display_path(path)} ({metric})")
    return quality, sources


def read_measurement(inputs, g0, run, path, result, scene, settings, calibrations, reference):
    timing = result.get("timing", {})
    calibration = median(row["ms_per_step"] for row in calibrations) if calibrations else None
    if calibration is None:
        inputs.missing.add(f"{display_path(run / 'calibration')}/**/dp_*calib*.json ({scene})")

    step = timing.get("ms_per_step")
    frame_mean = frame_median = None
    if camera_series(settings):
        if timing.get("interval_biased") is True:
            inputs.missing.add(f"{display_path(path)} (biased frame interval)")
        else:
            frame_mean = timing.get("frame_interval_s")
        frame = frame_mean
    elif settings["kind"] == "dp":
        frame = frames_mean(result, "seconds")
        if frame is None and step is not None:
            frame = step * settings["steps"] / 1000
    else:
        frame_mean = timing.get("frame_interval_s")
        frame_median = timing.get("frame_interval_median_s")
        frame = frame_median if frame_median is not None else frame_mean
    if frame is None:
        inputs.missing.add(f"{display_path(path)} (frame time)")

    segments = timing.get("segments_ms", {}).get("per_rank", [])
    maxima = {key: max(rank[key] for rank in segments) for key in SEGMENTS
              if len(segments) == settings["gpus"] and all(key in rank for rank in segments)}
    gap = None
    if settings["regularizer"] == "rank0" and "allreduce" in maxima:
        gap = maxima["allreduce"] - segments[0]["allreduce"]
    quality, sources = quality_for(inputs, g0, run, path, result, scene, settings)
    models = gpu_models(result["config"]) or sorted(
        {model for row in calibrations for model in row["gpu_models"]}
    )
    return {
        "path": display_path(path), "run": display_path(run), "gpu_models": models,
        "calibration_ms_per_step": calibration, "calibration_inputs": calibrations,
        "seed": result["config"].get("seed"), "quality_sources": sources, **quality,
        "raw_frame_s": frame, "raw_ms_per_step": step, "load_s": timing.get("load_s"),
        "frame_s": normalize_time(frame, calibration, reference),
        "raw_frame_mean_s": frame_mean, "raw_frame_median_s": frame_median,
        "frame_mean_s": normalize_time(frame_mean, calibration, reference),
        "frame_median_s": normalize_time(frame_median, calibration, reference),
        "ms_per_step": normalize_time(step, calibration, reference),
        "raw_segment_max_ms": maxima, "raw_segments_per_rank_ms": segments,
        "segment_max_ms": {key: normalize_time(value, calibration, reference)
                           for key, value in maxima.items()},
        "rank0_allreduce_gap_ms": normalize_time(gap, calibration, reference),
    }


def time_curve(settings):
    """Measured single-GPU frame time vs steps; the faster source wins per step count."""
    best = {}
    for entry in settings:
        if entry["gpus"] != 1 or not (entry["job"].startswith("C-seq-n")
                                      or re.fullmatch(r"(B-p1|D-p1-n\d+)", entry["job"])):
            continue
        for row in entry["measurements"]:
            if row["frame_s"] is None:
                continue
            point = {"steps": entry["steps"], "frame_s": row["frame_s"],
                     "raw_frame_s": row["raw_frame_s"], "path": row["path"]}
            if entry["steps"] not in best or point["frame_s"] < best[entry["steps"]]["frame_s"]:
                best[entry["steps"]] = point
    return [best[key] for key in sorted(best)]


def interpolate_time(points, steps):
    """Piecewise linear in steps; None outside the measured range (no extrapolation)."""
    if steps is None or not points:
        return None
    for lo, hi in zip(points, points[1:]):
        if lo["steps"] <= steps <= hi["steps"]:
            weight = (steps - lo["steps"]) / (hi["steps"] - lo["steps"])
            return lo["frame_s"] + weight * (hi["frame_s"] - lo["frame_s"])
    if len(points) == 1 and steps == points[0]["steps"]:
        return points[0]["frame_s"]
    return None


def borrow_camera_quality(inputs, settings):
    """Copy both metrics from one matching B measurement within this scene."""
    match_fields = ("kind", "gpus", "steps", "cameras", "regularizer", "mode", "adam")
    for entry in settings:
        if not camera_series(entry):
            continue
        candidates = [
            (candidate, source)
            for candidate in settings
            if candidate["job"] == f"B-p{entry['gpus']}" and candidate["adam"] == "none"
            and all(candidate[key] == entry[key] for key in match_fields)
            for source in candidate["measurements"]
            if all(source[metric] is not None for metric in METRICS)
        ]
        source = min(candidates, key=lambda item: (-item[0]["frames"], item[1]["path"]),
                     default=(None, None))[1]
        for row in entry["measurements"]:
            if source is None:
                inputs.missing.add(f"{row['path']} (matching B-p{entry['gpus']} quality)")
                continue
            for metric in METRICS:
                row[metric] = source[metric]
                row["quality_sources"][metric] = {"kind": "borrowed", "path": source["path"]}


def speedup(baseline, frame):
    return baseline / frame if baseline is not None and frame else None


def baselines(settings, curve):
    multiview = defaultdict(list)
    fixed = defaultdict(list)
    points = time_curve(settings)
    for entry in settings:
        entry["excluded"] = ("self-handoff on one worker: not a fair single-GPU baseline"
                             if entry["job"] == "C-w1" else None)
    for entry in settings:
        for row in entry["measurements"]:
            if row["frame_s"] is None:
                continue
            if re.fullmatch(r"E-p1-v\d+", entry["job"]) and entry["gpus"] == 1:
                multiview[entry["cameras"], entry["steps"]].append(row)
            if entry["job"] == "C-seq-n500" and entry["kind"] == "seq":
                fixed[entry["steps"]].append(row)

    for entry in settings:
        needs_b = entry["kind"] == "dp" and entry["cameras"] > 1
        matched = multiview[entry["cameras"], entry["steps"]] if needs_b else []
        sequential = fixed[entry["steps"]] if entry["kind"] == "ho" else []
        entry["baseline_b_inputs"] = [row["path"] for row in matched]
        entry["fixed_steps_baseline_inputs"] = [row["path"] for row in sequential]
        baseline_b = stats(row["frame_s"] for row in matched)
        fixed_baseline = stats(row["frame_s"] for row in sequential)
        for row in entry["measurements"]:
            steps = equivalent_steps(curve, row["train_psnr"])
            baseline_a = interpolate_time(points, steps)
            baseline_b_s = baseline_b["mean"] if baseline_b else None
            baseline = baseline_a
            if needs_b:
                baseline = (min(baseline_a, baseline_b_s)
                            if baseline_a is not None and baseline_b_s is not None else None)
            frame = row["frame_s"]
            # Both variants use the scene-reference baseline. Only the denominator's
            # conversion from the measured run to the scene reference differs.
            row.update(
                equivalent_steps=steps,
                equivalent_steps_status=("matched" if steps is not None else
                                         "missing quality or curve" if row["train_psnr"] is None
                                         or not any(point["train_psnr"] is not None for point in curve)
                                         else "out of range"),
                baseline_a_s=baseline_a,
                baseline_b_s=baseline_b_s,
                speedup=speedup(baseline, frame),
                speedup_mean_uncalibrated=speedup(baseline, row["raw_frame_mean_s"]),
                speedup_mean_calibrated=speedup(baseline, row["frame_mean_s"]),
                speedup_median_uncalibrated=speedup(baseline, row["raw_frame_median_s"]),
                speedup_median_calibrated=speedup(baseline, row["frame_median_s"]),
                fixed_steps_baseline_s=fixed_baseline["mean"] if fixed_baseline else None,
                fixed_steps_speedup=fixed_baseline["mean"] / frame if fixed_baseline and frame else None,
            )

        measurements = entry["measurements"]
        entry["time_curve_points"] = points
        entry["gpu_models"] = sorted({model for row in measurements for model in row["gpu_models"]})
        entry["quality_sources"] = sorted({source["kind"] for row in measurements
                                           for source in row["quality_sources"].values()})
        fields = (*METRICS, "equivalent_steps", "raw_frame_s", "raw_ms_per_step", "frame_s",
                  "raw_frame_mean_s", "raw_frame_median_s", "frame_mean_s", "frame_median_s",
                  "ms_per_step", "load_s", "baseline_a_s", "baseline_b_s", "speedup",
                  "speedup_mean_uncalibrated", "speedup_mean_calibrated",
                  "speedup_median_uncalibrated", "speedup_median_calibrated",
                  "fixed_steps_baseline_s", "fixed_steps_speedup", "rank0_allreduce_gap_ms")
        entry["stats"] = {field: stats(row[field] for row in measurements) for field in fields}
        entry["stats"]["baseline_b_s"] = baseline_b
        entry["stats"]["fixed_steps_baseline_s"] = fixed_baseline
        entry["stats"]["segment_max_ms"] = {
            key: stats(row["segment_max_ms"].get(key) for row in measurements) for key in SEGMENTS
        }


def camera_series(entry):
    return entry["kind"] == "dp" and re.fullmatch(r"T-p\d+", entry["job"]) is not None


def frame_series(entry):
    return (entry["kind"] == "ho" and entry["job"].startswith("C-w")
            and not entry.get("excluded"))


def profile_series(entry):
    return entry["kind"] == "dp" and entry["job"].startswith("A-p")


def is_target_run(run):
    """Measurements for the fixed quality targets (plan tgt); they calibrate among themselves."""
    return re.match(r"modal_2026.*_tgt", run.parent.name) is not None


def is_p0_run(run):
    """Later measurements on one GPU type, kept out of the first-sweep analysis.

    scripts/p0.py analyses the repeated runs and scripts/targets.py adds the target runs.
    """
    return (is_target_run(run)
            or re.match(r"modal_(2026112[89]|202612\d\d)", run.parent.name) is not None)


def summarize(inputs, mgpu, g0):
    # Repeat timing runs (*-rep*) stay out: reported values come from the first run of each setting.
    runs = sorted(run for run in mgpu.glob("modal_*/*")
                  if run.is_dir() and "-rep" not in run.name and not is_p0_run(run))
    by_run, by_scene = load_calibrations(inputs, runs)
    references = {scene: median(row["ms_per_step"] for row in calibrations)
                  for scene, calibrations in by_scene.items()}
    grouped = defaultdict(dict)
    for run in runs:
        for path in sorted(run.glob("*/*.json")):
            if not path.name.startswith(("dp_", "ho_", "seq_")):
                continue
            result = complete(inputs, path)
            if not result:
                continue
            scene = result.get("seq", path.parent.name)
            settings = result_settings(path, result)
            entry = grouped[scene].setdefault(tuple(settings.values()), {
                **settings, "measurements": [],
            })
            entry["measurements"].append(read_measurement(
                inputs, g0, run, path, result, scene, settings,
                by_run[run, scene], references.get(scene),
            ))
    scenes = {}
    g0_scenes = {path.parent.name for path in g0.glob("*/seq*_50_cc.json")}
    if not grouped:
        inputs.missing.add(f"{display_path(mgpu)}/modal_*/*/*/{{dp,ho,seq}}_*.json")
    for scene in sorted(g0_scenes | grouped.keys()):
        entries = sorted(grouped[scene].values(), key=lambda entry: (entry["job"], entry["gpus"]))
        reference = references.get(scene)
        curve = curve_for(inputs, g0, scene, reference)
        borrow_camera_quality(inputs, entries)
        baselines(entries, curve)
        for count in GPU_COUNTS:
            if not any(camera_series(entry) and entry["gpus"] == count for entry in entries):
                inputs.missing.add(f"{scene}: T-p{count}")
            if not any(frame_series(entry) and entry["gpus"] == count for entry in entries):
                inputs.missing.add(f"{scene}: frame parallel, {count} GPU(s)")
        if entries:
            for count in GPU_COUNTS[1:]:
                if not any(entry["job"] == f"E-p1-v{count}" and avg(entry, "frame_s") is not None
                           for entry in entries):
                    inputs.missing.add(f"{scene}: E-p1-v{count}")
                for reg in REGULARIZERS:
                    for mode in MODES:
                        job = f"A-p{count}-{reg}-{mode}"
                        if not any(entry["job"] == job and has_profile(entry) for entry in entries):
                            inputs.missing.add(f"{scene}: {job} profile segments")
            if not any(entry["job"] == "C-seq-n500" and avg(entry, "frame_s") is not None
                       for entry in entries):
                inputs.missing.add(f"{scene}: C-seq-n500")
        scenes[scene] = {
            "reference_calibration_ms_per_step": reference,
            "calibrations": by_scene[scene],
            "single_gpu_curve": curve,
            "single_gpu_time_curve": time_curve(entries),
            "settings": entries,
        }
    return {"scenes": scenes, **inputs.manifest_entry()}


def avg(entry, field):
    value = entry["stats"][field]
    return value["mean"] if value else None


def has_profile(entry):
    return all(entry["stats"]["segment_max_ms"][key] for key in SEGMENTS)


def frame_points(entries):
    """Use the compiled handoff sweep and retain other configurations as variants."""
    primary, variants = [], []
    for count in GPU_COUNTS:
        candidates = [entry for entry in entries if frame_series(entry) and entry["gpus"] == count]
        if candidates:
            chosen = min(candidates, key=lambda entry: (
                entry["mode"] != "compile", entry["eval"] != "none", entry["job"],
            ))
            primary.append(chosen)
            variants.extend(entry for entry in candidates if entry is not chosen)
    return primary, variants


def draw_series(ax, label, x, y, spread=None):
    color, line, marker = STYLES[label]
    style = dict(color=color, linestyle=line, marker=marker, label=label,
                 linewidth=1, markersize=4)
    if spread is None:
        ax.plot(x, y, **style)
    else:
        ax.errorbar(x, y, yerr=spread, capsize=2, **style)


def tradeoff_plot(out, scenes, field):
    panels = []
    for scene, data in scenes.items():
        entries = data["settings"]
        cameras = [entry for entry in entries if camera_series(entry)
                   and avg(entry, "frame_s") is not None and avg(entry, field) is not None]
        frames, variants = frame_points([
            entry for entry in entries
            if avg(entry, "frame_s") is not None and avg(entry, field) is not None
        ])
        if cameras or frames:
            panels.append((scene, data["single_gpu_curve"], cameras, frames, variants))
    if not panels:
        return False

    ylabel = {"train_psnr": "Training PSNR (dB)", "test_psnr_cc": "Held-out CC PSNR (dB)"}
    fig, axes = plt.subplots(1, len(panels), figsize=(3.65 * len(panels), 2.95),
                             layout="constrained", squeeze=False)
    for ax, (scene, curve, cameras, frames, variants) in zip(axes[0], panels):
        single = [point for point in curve if point["frame_s"] is not None and point[field] is not None]
        if single:
            draw_series(ax, "Single GPU", [point["frame_s"] for point in single],
                        [point[field] for point in single])
        for label, series, offset in (("Camera parallel (incl. loading)", cameras, -4),
                                      ("Frame parallel", frames, 4), ("Frame variants", variants, 4)):
            if series:
                draw_series(ax, label, [avg(entry, "frame_s") for entry in series],
                            [avg(entry, field) for entry in series])
                for entry in series:
                    ax.annotate(str(entry["gpus"]), (avg(entry, "frame_s"), avg(entry, field)),
                                xytext=(offset, 4), textcoords="offset points", fontsize=7,
                                ha="right" if offset < 0 else "left")
        ax.set(title=scene.capitalize(), xscale="log", xlabel="Calibrated time per frame (s)",
               ylabel=ylabel[field])
        ax.grid(axis="y", linewidth=0.5, alpha=0.3)
        ax.margins(x=0.12, y=0.12)
        ax.legend(loc="best", frameon=False)
    save_figure(fig, out)
    return True


def speedup_plot(out, scenes):
    panels = []
    for scene, data in scenes.items():
        entries = [entry for entry in data["settings"] if avg(entry, "speedup") is not None]
        cameras = [entry for entry in entries if camera_series(entry)]
        frames, variants = frame_points(entries)
        if cameras or frames:
            panels.append((scene, cameras, frames, variants))
    if not panels:
        return False

    fig, axes = plt.subplots(1, len(panels), figsize=(3.65 * len(panels), 2.95),
                             layout="constrained", squeeze=False)
    for ax, (scene, cameras, frames, variants) in zip(axes[0], panels):
        draw_series(ax, "Ideal", GPU_COUNTS, GPU_COUNTS)
        for label, series in (("Camera parallel (incl. loading)", cameras), ("Frame parallel", frames),
                              ("Frame variants", variants)):
            if not series:
                continue
            values = [entry["stats"]["speedup"] for entry in series]
            spread = [[abs(row["mean"] - row[bound]) for row in values] for bound in ("min", "max")]
            draw_series(ax, label, [entry["gpus"] for entry in series],
                        [row["mean"] for row in values], spread)
        ax.set(title=scene.capitalize(), xlabel="GPUs", ylabel="Matched-quality speedup",
               xticks=GPU_COUNTS, ylim=(0, None))
        ax.grid(axis="y", linewidth=0.5, alpha=0.3)
        ax.legend(loc="best", frameon=False)
    save_figure(fig, out)
    return True


def profile_plot(out, scenes):
    panels = [(scene, [entry for entry in data["settings"]
                       if profile_series(entry) and has_profile(entry)])
              for scene, data in scenes.items()]
    panels = [(scene, entries) for scene, entries in panels if entries]
    if not panels:
        return False

    labels = ("Image forward", "Reg. forward", "Backward", "Pack", "All-reduce", "Unpack", "Adam")
    hatches = ("", "//", "..", "++", "", "oo", "\\\\")
    colors = ("#d9e7f2", "#f7c682", "#b8c8d5", "#f5f5f5", "#92a7bb", "#ffffff", "#dddddd")
    counts = [count for count in GPU_COUNTS[1:]
              if any(entry["gpus"] == count for _, entries in panels for entry in entries)]
    labels_y = [(mode, reg) for mode in MODES for reg in REGULARIZERS]
    fig, axes = plt.subplots(len(panels), len(counts), figsize=(2.7 + 1.9 * len(counts), 3 * len(panels)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for (scene, entries), row in zip(panels, axes):
        for count, ax in zip(counts, row):
            for y, (mode, reg) in enumerate(labels_y):
                entry = next((entry for entry in entries if
                              (entry["gpus"], entry["mode"], entry["regularizer"]) == (count, mode, reg)),
                             None)
                if entry is None:
                    continue
                left = 0
                for key, color, hatch in zip(SEGMENTS, colors, hatches):
                    width = entry["stats"]["segment_max_ms"][key]["mean"]
                    ax.barh(y, width, left=left, height=0.62, color=color, hatch=hatch,
                            edgecolor="#333333", linewidth=0.4)
                    left += width
                    gap = avg(entry, "rank0_allreduce_gap_ms")
                    if key == "allreduce" and gap:
                        ax.barh(y, gap, left=left - gap, height=0.62, facecolor="none",
                                hatch="xx", edgecolor="#333333", linewidth=0.4)
            ax.set(title=f"{scene.capitalize()} / {count} GPUs",
                   yticks=range(len(labels_y)), yticklabels=[f"{mode.title()} / {reg}" for mode, reg in labels_y],
                   xlabel="Calibrated segment time (ms)", ylim=(len(labels_y) - 0.5, -0.5))
            ax.grid(axis="x", linewidth=0.5, alpha=0.3)
            ax.set_axisbelow(True)
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=color, edgecolor="#333333", hatch=hatch, label=label)
               for color, hatch, label in zip(colors, hatches, labels)]
    handles.append(Patch(facecolor="none", edgecolor="#333333", hatch="xx", label="Rank0 imbalance"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    save_figure(fig, out)
    return True


def models_cell(entry):
    special = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}
    models = "/".join(entry["gpu_models"])
    return "".join(special.get(char, char) for char in models) or "--"


def speedup_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        for entry in data["settings"]:
            if entry.get("excluded") or not (
                camera_series(entry) or re.match(r"(?:C-w|C-seq|D-p|E-p)", entry["job"])
            ):
                continue
            quality = " / ".join(entry["quality_sources"]) or "--"
            steps = avg(entry, "equivalent_steps")
            status = {row["equivalent_steps_status"] for row in entry["measurements"]}
            step_cell = decimal(steps) + (r"$^{*}$" if "out of range" in status else "")
            rows.append([
                scene.capitalize(), entry["job"], models_cell(entry), quality,
                decimal(avg(entry, "train_psnr")), decimal(avg(entry, "test_psnr_cc")),
                decimal(avg(entry, "frame_s")), step_cell, decimal(avg(entry, "baseline_a_s")),
                decimal(avg(entry, "baseline_b_s")), decimal(avg(entry, "speedup")),
                decimal(avg(entry, "fixed_steps_speedup")),
            ])
    rows.append([r"\multicolumn{12}{l}{\footnotesize Times use the scene calibration median. "
                 r"$^{*}$ Beyond the single-GPU quality curve for one or more runs.}"])
    rows.append([r"\multicolumn{12}{l}{\footnotesize Baselines (a) fewer steps, (b) matched camera count. "
                 r"Fixed-step speedup uses C-seq-n500.}"])
    rows.append([r"\multicolumn{12}{l}{\footnotesize T uses mean frame intervals including image loading "
                 r"and quality from B. C uses median intervals including image loading.}"])
    rows.append([r"\multicolumn{12}{l}{\footnotesize D and E times exclude image loading. "
                 r"Baseline (a) interpolates measured single-GPU time vs steps.}"])
    headings = ["Scene", "Setting", "GPU model", "Quality",
                r"\shortstack{Train\\(dB)}", r"\shortstack{Test CC\\(dB)}",
                r"\shortstack{Time\\(s)}", r"\shortstack{Equiv.\\steps}",
                "(a), s", "(b), s", r"\shortstack{Quality\\speedup}", r"\shortstack{Fixed\\speedup}"]
    table(out, "@{}llllrrrrrrrr@{}", [headings], rows)


def regularizer_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        for entry in data["settings"]:
            if not profile_series(entry):
                continue
            parts = entry["stats"]["segment_max_ms"]
            rows.append([
                scene.capitalize(), str(entry["gpus"]), models_cell(entry), entry["mode"],
                entry["regularizer"], decimal(avg(entry, "ms_per_step")),
                *(decimal(parts[key]["mean"] if parts[key] else None) for key in SEGMENTS),
                decimal(avg(entry, "rank0_allreduce_gap_ms")),
            ])
    rows.append([r"\multicolumn{14}{l}{\footnotesize Calibrated milliseconds per step. Each segment "
                 r"uses its rank maximum. Gap is the rank0 all-reduce imbalance.}"])
    headings = ["Scene", "GPUs", "GPU model", "Mode", "Reg.", "Step", "Image", "Reg. fwd",
                "Back.", "Pack", "Reduce", "Unpack", "Adam", "Gap"]
    table(out, "@{}lrlllrrrrrrrrr@{}", [headings], rows)


def generate(out, mgpu, g0):
    inputs = Inputs()
    summary = summarize(inputs, mgpu, g0)
    scenes = summary["scenes"]
    manifest = {}
    plots = (
        ("figures/fig_mgpu_train.pdf", tradeoff_plot, ("train_psnr",)),
        ("figures/fig_mgpu_test_cc.pdf", tradeoff_plot, ("test_psnr_cc",)),
        ("figures/fig_mgpu_speedup.pdf", speedup_plot, ()),
        ("figures/fig_mgpu_reg.pdf", profile_plot, ()),
    )
    for name, plot, args in plots:
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        generated = plot(dest, scenes, *args)
        manifest[name] = {**inputs.manifest_entry(), "generated": generated}
        if not generated:
            dest.unlink(missing_ok=True)
    for name, write in (("tables/tab_mgpu_speedup.tex", speedup_table),
                        ("tables/tab_mgpu_reg.tex", regularizer_table)):
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        write(dest, scenes)
        manifest[name] = inputs.manifest_entry()
    name = "figures/mgpu_summary.json"
    (out / name).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest[name] = inputs.manifest_entry()
    return manifest
