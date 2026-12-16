"""Matched-quality measurements and an offline, low-GPU-calibrated runtime model."""

import json
import math
import re
from itertools import combinations
from statistics import mean, stdev

from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import mgpu_figs as mg
from make_all import Inputs, ROOT, SEED_ROWS, STEP_PARTS, decimal, display_path, g0_run
from make_all import plt, save_figure, table


SCENES = ("basketball", "juggle")
EPSILONS = (0.0, 0.03, 0.05, 0.10)
TEST_EPSILON = "0.03"  # The plot and ranking use this slice of the full sweep.
TRAIN, TEST = mg.METRICS
# E12 budgets, plus a four-GPU timing-only configuration with no matching E12 run.
HYBRIDS = ((2, 2, 124, 62), (2, 4, 62, 31), (2, 4, 124, 62),
           (4, 2, 124, 31), (4, 2, 250, 62))


def log_mix(lo, hi, x):
    return math.log(x / lo) / math.log(hi / lo)


def lerp(a, b, weight):
    return a + weight * (b - a)


def test_baseline(curve, times, multiview, target):
    """Minimize time over every feasible interval, including isolated points."""
    if target is None:
        return None

    def sequential(steps, quality, sources):
        frame = mg.interpolate_time(times, steps)
        if frame is None:
            return
        time_sources = [p["path"] for p in times if p["steps"] == steps]
        if not time_sources:
            time_sources = [
                times[i]["path"] for i in (
                    max(i for i, p in enumerate(times) if p["steps"] < steps),
                    min(i for i, p in enumerate(times) if p["steps"] > steps),
                )
            ]
        candidates.append({"kind": "sequential", "steps": steps, "frame_s": frame,
                           TEST: quality, "quality_paths": sources,
                           "timing_paths": time_sources})

    candidates = [point for point in multiview if point[TEST] is not None and point[TEST] >= target]
    for point in curve:
        if point[TEST] is not None and point[TEST] >= target:
            sequential(point["steps"], point[TEST], [point["path"]])
    for a, b in zip(curve, curve[1:]):
        qa, qb = a[TEST], b[TEST]
        if not times or qa is None or qb is None or max(qa, qb) < target:
            continue
        lo, hi = a["steps"], b["steps"]
        if min(qa, qb) < target:
            crossing = lo * (hi / lo) ** ((target - qa) / (qb - qa))
            lo, hi = (crossing, hi) if qa < qb else (lo, crossing)
        lo, hi = max(lo, times[0]["steps"]), min(hi, times[-1]["steps"])
        if lo <= hi:
            # Time is linear between its knots, so an interval minimum is at an endpoint or knot.
            steps_to_check = sorted({lo, hi, *(p["steps"] for p in times if lo < p["steps"] < hi)})
            for steps in steps_to_check:
                quality = lerp(qa, qb, log_mix(a["steps"], b["steps"], steps))
                sequential(steps, max(target, quality), [a["path"], b["path"]])
    return min(candidates, key=lambda point: point["frame_s"], default=None)


def test_matches(curve, times, multiview, quality, calibrated, raw=None):
    matches = {}
    for eps in EPSILONS:
        target = quality - eps if quality is not None else None
        baseline = test_baseline(curve, times, multiview, target)
        seconds = baseline["frame_s"] if baseline else None
        matches[f"{eps:.2f}"] = {
            "target_db": target, "baseline": baseline,
            "status": "missing quality" if quality is None else "matched" if baseline else "none",
            "speedup_calibrated": mg.speedup(seconds, calibrated),
            "speedup_raw": mg.speedup(seconds, raw),
        }
    return matches


def benchmark_entries(data):
    return [e for e in data["settings"] if e["gpus"] > 1
            and (mg.camera_series(e) or mg.frame_series(e))]


def camera_baselines(settings, reference=None):
    """One-GPU E times paired with matching 50-frame B quality, or timings alone for the model."""
    candidates = []
    for entry in settings:
        cameras, steps = entry["cameras"], entry["steps"]
        if not (entry["gpus"] == 1 and cameras in (2, 4, 8)
                and entry["job"] == f"E-p1-v{cameras}"):
            continue
        b_rows = sorted(
            (row for b in settings if b["job"] == f"B-p{cameras}" and b["frames"] == 50
             and b["adam"] == "none" and all(b[k] == entry[k] for k in
                 ("cameras", "steps", "regularizer", "mode", "adam"))
             for row in b["measurements"] if row[TEST] is not None),
            key=lambda row: row["path"],
        ) if reference is None else []
        for row in entry["measurements"]:
            seconds = row["frame_s"] if reference is None else calibrated(row, "raw_frame_s", reference)
            if seconds is None:
                continue
            quality = b_rows[0] if b_rows else {}
            candidates.append({
                "kind": entry["job"], "cameras": cameras, "steps": steps, "frame_s": seconds,
                TEST: quality.get(TEST), "quality_paths": [quality["path"]] if quality else [],
                "timing_paths": [row["path"]],
                "timing_calibration_paths": calibration_paths(row),
            })
    return candidates


def seed_stats(inputs, g0):
    seeds = {}
    for schedule in SEED_ROWS:
        paths = [g0_run(g0, "basketball", schedule, suffix) for suffix in ("", "_s2", "_s3")]
        values = [mg.frames_mean(mg.complete(inputs, path), TEST, last=49) for path in paths]
        present = [value for value in values if value is not None]
        sigma = stdev(present) if len(present) == len(paths) else None
        seeds[schedule] = {"n": len(present), "sd_db": sigma, "paths": list(map(display_path, paths))}
    return seeds


def measured_speedups(inputs, scenes, g0):
    rows, scene_baselines = [], {}
    for scene, data in scenes.items():
        curve, times = data["single_gpu_curve"], data["single_gpu_time_curve"]
        e_candidates = camera_baselines(data["settings"])
        scene_baselines[scene] = {"quality_curve": curve, "time_curve": times,
                                  "multiview": e_candidates,
                                  "reference_ms": data["reference_calibration_ms_per_step"]}
        inputs.used.update(p["path"] for p in (*curve, *times, *data["calibrations"]))
        for candidate in e_candidates:
            inputs.used.update(candidate["quality_paths"] + candidate["timing_paths"]
                               + candidate["timing_calibration_paths"])
        for entry in benchmark_entries(data):
            for row in entry["measurements"]:
                inputs.used.update([row["path"], *calibration_paths(row),
                                    *(source["path"] for source in row["quality_sources"].values())])
                rows.append({
                    "scene": scene, "job": entry["job"], "gpus": entry["gpus"],
                    "path": row["path"], "quality_sources": row["quality_sources"],
                    "frame_mean_s_raw": row["raw_frame_mean_s"],
                    "frame_mean_s_calibrated": row["frame_mean_s"],
                    TEST: row[TEST], TRAIN: row[TRAIN],
                    "test": test_matches(curve, times, e_candidates, row[TEST],
                                         row["frame_mean_s"], row["raw_frame_mean_s"]),
                    "train_f11": {key: row[key] for key in (
                        "equivalent_steps", "baseline_a_s", "baseline_b_s",
                        "speedup_mean_calibrated", "speedup_mean_uncalibrated")},
                })
    return {"rows": rows, "baselines": scene_baselines,
            "basketball_test_seed_variation": seed_stats(inputs, g0)}


def calibration_paths(row):
    return [p["path"] for p in row["calibration_inputs"]]


def calibrated(row, field, reference):
    return mg.normalize_time(row[field], row["calibration_ms_per_step"], reference)


def measurement(data, job):
    return next((row for e in data["settings"] if e["job"] == job and e["gpus"] <= 2
                 for row in e["measurements"]), None)


def parameter(value, sources, method, estimated=False):
    return {"value": value, "sources": sorted(set(sources)), "method": method, "estimated": estimated}


def profile_calibration(inputs, basketball):
    profile = {}
    for reg in ("replicate", "shard"):
        row = measurement(basketball, f"A-p2-{reg}-compile")
        if row is None or not row["raw_segments_per_rank_ms"] or not row["calibration_ms_per_step"]:
            return {}
        inputs.used.update([row["path"], *calibration_paths(row)])
        profile[reg] = row
    shard = profile["shard"]
    compute = {}
    for reg, row in profile.items():
        compute[reg] = max(rank["image_fwd"] + rank["reg_fwd"] + rank["backward"]
                           for rank in row["raw_segments_per_rank_ms"])
    sources = [row["path"] for row in profile.values()]
    return {
        "compute_savings_ms_2": parameter(compute["replicate"] - compute["shard"], sources,
                                         "Difference of slowest-rank compute segment sums", True),
        "allreduce_ms_2": parameter(max(r["allreduce"] for r in shard["raw_segments_per_rank_ms"]),
                                   [shard["path"]], "Rank maximum"),
        "pack_unpack_ms_2": parameter(max(r["pack"] + r["unpack"]
                                          for r in shard["raw_segments_per_rank_ms"]),
                                      [shard["path"]], "Rank maximum of pack + unpack"),
        "reference_ms": parameter(shard["calibration_ms_per_step"], calibration_paths(shard),
                                  "A-p2 run single-GPU calibration"),
    }


def handoff_parameters(inputs, row, reference):
    if row is None or row["calibration_ms_per_step"] is None:
        return {}
    path = (ROOT / row["path"]).with_suffix(".events.jsonl")
    if not path.is_file():
        inputs.missing.add(display_path(path))
        return {}
    events = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["frame"] > 3:  # Both workers have already sent and received once.
                events.setdefault(event["ev"], {})[event["frame"]] = event
    sends, receives, starts, ends = (events.get(kind, {}) for kind in
                                    ("handoff_sent", "handoff_recv", "frame_start", "frame_end"))
    if not all((sends, receives, starts, ends)):
        inputs.missing.add(f"{display_path(path)} (steady-state events)")
        return {}
    steps = inputs.read(ROOT / row["path"])["config"]["N"]

    def send_ms(frame):
        return sends.get(frame, {}).get("send_ms", 0)

    names = {
        "handoff_step_ms": (mean((event["train_ms"] - send_ms(frame)) / steps
                                 for frame, event in ends.items()), "Training minus send, per update"),
        "send_ms": (mean(e["send_ms"] for e in sends.values()), "Send including packet copy"),
        "recv_ms": (mean(e["recv_ms"] - e["start_ms"] for e in receives.values()),
                    "Receive excluding initialization and queue wait"),
        "init_ms": (mean(e["start_ms"] for e in starts.values()), "Frame initialization"),
        "handoff_load_ms": (mean(e["load_ms"] for e in starts.values()), "Exposed frame-loading time"),
    }
    inputs.used.update([display_path(path), *calibration_paths(row)])
    return {key: parameter(mg.normalize_time(value, row["calibration_ms_per_step"], reference),
                           [display_path(path), row["path"], *calibration_paths(row)],
                           f"Mean after frame 3, {method}", True)
            for key, (value, method) in names.items()}


def fit_runtime(inputs, scenes, g0):
    """Read timings only from single-GPU and two-GPU rows; never use the pooled reference."""
    if "basketball" not in scenes:
        return {}, {}
    profile = profile_calibration(inputs, scenes["basketball"])
    if not profile:
        return {}, {}
    by_scene = {}
    for scene, data in scenes.items():
        t1, t2 = (measurement(data, f"T-p{i}") for i in (1, 2))
        parts_path = g0 / scene / "profile_step.json"
        parts = inputs.read(parts_path).get("segmented_ms", {})
        if not t1 or not t2 or t1["calibration_ms_per_step"] is None or not parts:
            continue
        reference = t1["calibration_ms_per_step"]
        sources = [display_path(parts_path), t1["path"], *calibration_paths(t1)]
        inputs.used.update([*sources, t2["path"], *calibration_paths(t2)])
        image_keys = [key for _, _, _, keys in STEP_PARTS for key in keys
                      if keys not in (("regularisers",), ("backward_regularisers",), ("adam",))
                      for key in keys]
        single_ms = t1["raw_ms_per_step"]
        total = sum(parts[key] for key in (*image_keys, "regularisers", "backward_regularisers", "adam"))
        p = {"reference_ms": parameter(reference, calibration_paths(t1),
                                       "Single-GPU calibration in T-p1 run")}
        for name, value in (
            ("image_ms", sum(parts[key] for key in image_keys)),
            ("regularizer_ms", parts["regularisers"] + parts["backward_regularisers"]),
            ("adam_ms", parts["adam"]),
        ):
            p[name] = parameter(single_ms * value / total, sources,
                                "Local single-GPU profile share times compiled T-p1 step", True)
        for count, row in ((1, t1), (2, t2)):
            p[f"camera_load_ms_{count}"] = parameter(
                1000 * calibrated(row, "load_s", reference),
                [row["path"], *calibration_paths(row)], "T load wait plus upload")
        for key in ("allreduce_ms_2", "pack_unpack_ms_2"):
            p[key] = parameter(
                profile[key]["value"] * reference / profile["reference_ms"]["value"],
                profile[key]["sources"] + profile["reference_ms"]["sources"] + p["reference_ms"]["sources"],
                "A-p2 shard, converted to scene reference", scene != "basketball")
        p["frame"] = {}
        for mode, job in (("compile", "C-w2-L250"), ("eager", "C-w2")):
            frame = handoff_parameters(inputs, measurement(data, job), reference)
            if frame:
                p["frame"][mode] = frame
        by_scene[scene] = p
    if "basketball" not in by_scene:
        return profile, {}
    reg = by_scene["basketball"]["regularizer_ms"]
    share = 2 * profile["compute_savings_ms_2"]["value"] / profile["reference_ms"]["value"]
    share *= by_scene["basketball"]["reference_ms"]["value"] / reg["value"]
    shard = parameter(min(1, max(0, share)),
                      reg["sources"] + profile["compute_savings_ms_2"]["sources"]
                      + profile["reference_ms"]["sources"],
                      "Twice the 2-GPU compute saving divided by estimated full regularizer cost", True)
    for p in by_scene.values():
        p["sharded_fraction"] = shard
    return profile, by_scene


def model_times(data, reference):
    entries = []
    for entry in data["settings"]:
        if entry["gpus"] != 1:
            continue
        measurements = [
            {**row, "frame_s": calibrated(row, "raw_frame_s", reference)}
            for row in entry["measurements"]
        ]
        entries.append({**entry, "measurements": measurements})
    return mg.time_curve(entries)


def simulation_quality(inputs, g0, scene, schedule):
    path = g0_run(g0, scene, schedule)
    result = mg.complete(inputs, path)
    return {**{metric: mg.frames_mean(result, metric, last=49) for metric in mg.METRICS},
            "paths": [display_path(path)] if result else [],
            "method": "single-GPU simulation" if result else "missing simulation"}


def mix_quality(a, b, weight, method):
    return {
        **{metric: lerp(a[metric], b[metric], weight)
           if a[metric] is not None and b[metric] is not None else None for metric in mg.METRICS},
        "paths": [*a["paths"], *b["paths"]], "method": method,
    }


def configurations(inputs, g0, scene):
    camera = {}
    for count in (1, 2, 4, 8):
        name = "seqn62" if count == 1 else f"b{count}N62"
        camera[count] = simulation_quality(inputs, g0, scene, name)
    for count in (2, 4):
        if not camera[count]["paths"]:
            camera[count] = mix_quality(camera[1], camera[8], log_mix(1, 8, count),
                                        "estimated by log-camera interpolation at N=62")

    configs = []
    for p in (2, 4, 8):
        configs.append({"job": f"T-p{p}", "kind": "camera", "gpus": p, "groups": 1,
                        "cameras": p, "steps": 62, "release": None, "mode": "compile",
                        "quality": camera[p]})
    handoffs = [(f"C-w{p}-L{500 // p}", p, 500 // p, "compile") for p in (2, 4, 8)]
    if scene == "basketball":
        handoffs += [("C-w2", 2, 62, "eager"), ("C-w4-L125-eager", 4, 125, "eager")]
    for job, p, release, mode in handoffs:
        quality = simulation_quality(inputs, g0, scene, f"wfcN500L{release}")
        if not quality["paths"] and 62 < release < 500:
            low = simulation_quality(inputs, g0, scene, "wfcN500L62")
            high = simulation_quality(inputs, g0, scene, "seqn500")
            quality = mix_quality(low, high, log_mix(62, 500, release),
                                  "estimated by log-release interpolation at N=500")
        configs.append({"job": job, "kind": "frame", "gpus": p, "groups": p, "cameras": 1,
                        "steps": 500, "release": release, "mode": mode, "quality": quality})

    for f, b, n, release in HYBRIDS:
        quality = simulation_quality(inputs, g0, scene, f"wfcN{n}L{release}b{b}")
        configs.append({"job": f"H-f{f}b{b}-N{n}-L{release}", "kind": "hybrid", "gpus": f * b,
                        "groups": f, "cameras": b, "steps": n, "release": release,
                        "mode": "compile", "quality": quality})
    return configs, camera


def frame_interval(config, params, regularizer=1, allreduce=1):
    def value(name):
        return params[name]["value"]

    b, f, n = (config[k] for k in ("cameras", "groups", "steps"))
    r = value("regularizer_ms")
    shard = r * value("sharded_fraction")
    camera_step = (
        value("image_ms") + regularizer * (r - shard + shard / b) + value("adam_ms")
        + 2 * (1 - 1 / b) * allreduce * value("allreduce_ms_2")
        + (value("pack_unpack_ms_2") if b > 1 else 0)
    )
    load_extra = (b - 1) * max(0, value("camera_load_ms_2") - value("camera_load_ms_1"))
    if config["kind"] == "camera":
        return (n * camera_step + value("camera_load_ms_1") + load_extra) / 1000
    frame = params["frame"].get(config["mode"])
    if not frame:
        return None
    # A single-view frame worker uses the handoff engine's calibrated step time.
    step = (frame["handoff_step_ms"]["value"] + (regularizer - 1) * r
            if b == 1 else camera_step)
    transfer = frame["send_ms"]["value"] + frame["recv_ms"]["value"]
    init = frame["init_ms"]["value"]
    load = frame["handoff_load_ms"]["value"] + load_extra
    return max(config["release"] * step + transfer + init,
               (n * step + transfer + init + load) / f) / 1000


def predictions(configs, params, curve, times, e_times, camera, *,
                regularizer=1, slack=1, camera_gain=1, allreduce=1):
    curve = [{**point, "steps": point["steps"] / slack} for point in curve]

    def adjust(quality, b):
        if camera_gain == 1 or b == 1:
            return quality
        return {**quality, **{
            metric: quality[metric] + (camera_gain - 1) * (camera[b][metric] - camera[1][metric])
            if all(value is not None for value in (quality[metric], camera[b][metric], camera[1][metric]))
            else quality[metric] for metric in mg.METRICS
        }}

    e_candidates = [{**p, TEST: adjust(camera[p["cameras"]], p["cameras"])[TEST],
                     "quality_paths": camera[p["cameras"]]["paths"]}
                    for p in e_times if p["steps"] == 62]
    rows = []
    for config in configs:
        b = config["cameras"]
        quality = adjust(config["quality"], b)
        interval = frame_interval(config, params, regularizer, allreduce)
        steps = mg.equivalent_steps(curve, quality[TRAIN])
        single = mg.interpolate_time(times, steps)
        batch = None
        baseline = single
        if config["kind"] == "camera":
            batch = [p["frame_s"] for p in e_times if (p["cameras"], p["steps"]) == (b, config["steps"])]
            batch = mean(batch) if batch else None  # Same matched-batch rule.
            baseline = min(single, batch) if single is not None and batch is not None else None
        rows.append({**config, "quality": quality, "frame_mean_s": interval,
                     "train_equivalent_steps": steps, "train_baseline_a_s": single,
                     "train_baseline_b_s": batch, "train_speedup": mg.speedup(baseline, interval),
                     "test": test_matches(curve, times, e_candidates, quality[TEST], interval)})
    return rows


def ratios(row):
    return {
        "interval": row["frame_mean_s"],
        "train": row["train_speedup"],
        **{f"test_{eps}": match["speedup_calibrated"] for eps, match in row["test"].items()},
    }


def actual_ratios(run):
    return {
        "interval": run["frame_mean_s_model_reference"],
        "train": run["train_f11"]["speedup_mean_calibrated"],
        **{f"test_{eps}": match["speedup_calibrated"] for eps, match in run["test"].items()},
    }


def winners(rows):
    result = {}
    for p in (2, 4, 8):
        same_count = {row["job"]: ratios(row) for row in rows if row["gpus"] == p}
        result[str(p)] = {}
        for metric in next(iter(same_count.values()), {}):
            values = {job: value[metric] for job, value in same_count.items() if value[metric] is not None}
            best = (min(values.values()) if metric == "interval" else max(values.values())) if values else None
            result[str(p)][metric] = sorted(job for job, val in values.items() if val == best)
    return result


def sensitivity(configs, params, curve, times, e_times, camera, nominal):
    reference = winners(nominal)
    result = {}
    for axis in ("regularizer", "slack", "camera_gain", "allreduce"):
        result[axis] = {}
        for factor in (0.75, 1.25):
            selected = winners(predictions(configs, params, curve, times, e_times, camera, **{axis: factor}))
            result[axis][str(factor)] = {
                p: {metric: {"winners": jobs, "changed": jobs != reference[p][metric]}
                    for metric, jobs in metrics.items()}
                for p, metrics in selected.items()
            }
    return result


def attach_actual(rows, actual, entries, reference):
    by_path = {row["path"]: row for e in entries for row in e["measurements"]}
    for row in rows:
        predicted = ratios(row)
        row["actual"] = []
        for run in actual:
            if run["job"] != row["job"]:
                continue
            run = {**run, "frame_mean_s_model_reference": calibrated(
                by_path[run["path"]], "raw_frame_mean_s", reference)}
            run["relative_error"] = {
                k: (predicted[k] / value - 1 if value and predicted[k] is not None else None)
                for k, value in actual_ratios(run).items()
            }
            row["actual"].append(run)


def validation(rows):
    result = {}
    for metric in ("interval", "train", *(f"test_{eps:.2f}" for eps in EPSILONS)):
        errors = [abs(run["relative_error"][metric]) for row in rows if row["gpus"] in (4, 8)
                  for run in row["actual"] if run["relative_error"][metric] is not None]
        result[metric] = {"n": len(errors), "mean_absolute_relative_error": mean(errors) if errors else None}
    return result


def ranking(rows):
    result = {}
    for p in (2, 4, 8):
        result[str(p)] = {}
        for metric in ("interval", "train", *(f"test_{eps:.2f}" for eps in EPSILONS)):
            comparable = []
            for row in rows:
                predicted = ratios(row)[metric]
                if row["gpus"] != p or predicted is None:
                    continue
                measured = [actual_ratios(run)[metric] for run in row["actual"]]
                values = [value for value in measured if value is not None]
                if values:
                    comparable.append((predicted, mean(values)))
            pairs = list(combinations(comparable, 2))
            correct = sum((a[0] > b[0]) == (a[1] > b[1]) if a[0] != b[0] and a[1] != b[1]
                          else a[0] == b[0] and a[1] == b[1] for a, b in pairs)
            result[str(p)][metric] = {"n_configurations": len(comparable), "n_pairs": len(pairs),
                                      "correct": correct, "accuracy": correct / len(pairs) if pairs else None}
    return result


def build_model(inputs, scenes, g0, speedups):
    profile, fit = fit_runtime(inputs, scenes, g0)
    result = {}
    for scene, params in fit.items():
        data = scenes[scene]
        reference = params["reference_ms"]["value"]
        curve = data["single_gpu_curve"]
        times = model_times(data, reference)
        e_times = camera_baselines(data["settings"], reference)
        configs, camera = configurations(inputs, g0, scene)
        inputs.used.update(point["path"] for point in (*curve, *times))
        for point in e_times:
            inputs.used.update(point["timing_paths"] + point["timing_calibration_paths"])
        for entry in data["settings"]:
            for row in entry["measurements"]:
                if any(point["path"] == row["path"] for point in times):
                    inputs.used.update(calibration_paths(row))
        nominal = predictions(configs, params, curve, times, e_times, camera)
        actual = [row for row in speedups["rows"] if row["scene"] == scene]
        attach_actual(nominal, actual, benchmark_entries(data), reference)
        result[scene] = {
            "parameters": params, "training_curve": [
                {key: point[key] for key in ("steps", TRAIN, TEST, "path")} for point in curve
            ],
            "single_gpu_time_curve": times, "single_gpu_multiview_times": e_times,
            "simulated_camera_quality": camera, "rows": nominal,
            "ranking": ranking(nominal), "validation": validation(nominal), "winners": winners(nominal),
            "sensitivity": sensitivity(configs, params, curve, times, e_times, camera, nominal),
        }
    return {"two_gpu_profile": profile, "fit_and_prediction_sources": inputs.manifest_entry(),
            "scenes": result, "held_out_validation": validation(
                [row for scene in result.values() for row in scene["rows"]])}


def speedup_table(out, speedups):
    rows = []
    for row in speedups["rows"]:
        train = row["train_f11"]
        rows.append([
            row["scene"].capitalize(), row["job"],
            f"{decimal(row[TEST])} / {decimal(row[TRAIN])}",
            f"{decimal(row['frame_mean_s_raw'])} / {decimal(row['frame_mean_s_calibrated'])}",
            f"{decimal(train['speedup_mean_uncalibrated'])} / {decimal(train['speedup_mean_calibrated'])}",
            *(f"{decimal(match['speedup_raw'])} / {decimal(match['speedup_calibrated'])}"
              if match["baseline"] else match["status"] for match in row["test"].values()),
        ])
    rows += [[r"\multicolumn{9}{l}{\footnotesize Each pair of times or ratios is raw / calibrated. "
              r"Both denominators use mean frame intervals.}"],
             [r"\multicolumn{9}{l}{\footnotesize Single-GPU multi-view baselines take quality from 50-frame "
              r"camera-split runs with the same views and steps.}"],
             [r"\multicolumn{9}{l}{\footnotesize Test speedups match test CC within $\epsilon$; train "
              r"speedups use the train-matched baseline.}"]]
    for name, seed in speedups["basketball_test_seed_variation"].items():
        sd = f"{seed['sd_db']:.4f}" if seed["sd_db"] is not None else "--"
        rows.append([rf"\multicolumn{{9}}{{l}}{{\footnotesize Basketball test seed SD ({name}, "
                     rf"$n={seed['n']}$) {sd} dB.}}"])
    headings = [["Scene", "Setting", r"\shortstack{Test / train\\(dB)}",
                 r"\shortstack{Interval\\(s)}", "Train speedup",
                 r"\multicolumn{4}{c}{Test speedup at $\epsilon$ (dB)}"],
                ["", "", "", "", "", *(f"{eps:.2f}" for eps in EPSILONS)]]
    table(out, "@{}llrrrrrrr@{}", headings, rows)


def interval_plot(out, scenes):
    fig, axes = plt.subplots(1, len(scenes), figsize=(3.55 * len(scenes), 2.25),
                             squeeze=False, layout="constrained")
    for ax, (scene, data) in zip(axes[0], scenes.items()):
        values = []
        for kind, marker, color in (("camera", "o", "#0072B2"), ("frame", "^", "#975200")):
            for row in data["rows"]:
                y = row["frame_mean_s"]
                if row["kind"] != kind or y is None:
                    continue
                for actual in row["actual"]:
                    x = actual["frame_mean_s_model_reference"]
                    if x is None:
                        continue
                    values.extend((x, y))
                    ax.scatter(x, y, marker=marker, color=color, s=22, facecolors=(
                        "none" if row["gpus"] == 2 else color))
                    label = str(row["gpus"]) + ("e" if row["mode"] == "eager" else "")
                    if kind == "camera":
                        offset = {2: (-10, -11), 4: (6, -11), 8: (6, 8)}[row["gpus"]]
                    else:
                        offset = (5, -10) if row["gpus"] == 8 else (4, 5)
                    ax.annotate(label, (x, y), textcoords="offset points", xytext=offset)
        if values:
            bounds = (min(values) * 0.74, max(values) * 1.3)
            ax.plot(bounds, bounds, ":", color="#555555", linewidth=0.8)
            ax.set(xlim=bounds, ylim=bounds, xscale="log", yscale="log")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(FixedLocator([v for v in (1, 1.5, 2, 3, 4, 6, 8)
                                                     if bounds[0] <= v <= bounds[1]]))
                axis.set_major_formatter(ScalarFormatter())
                axis.set_minor_formatter(NullFormatter())
        ax.set(title=scene.capitalize(), xlabel="Measured mean interval (s)",
               ylabel="Predicted mean interval (s)")
        ax.grid(alpha=0.2)
    fig.supxlabel("Circle: camera   Triangle: frame   Open: 2-GPU calibration   e: eager")
    save_figure(fig, out)


def speedup_plot(out, scenes):
    fig, axes = plt.subplots(len(scenes), 3, figsize=(9.1, 2.65 * len(scenes)),
                             squeeze=False, layout="constrained", sharex=True)
    for axes_row, (scene, data) in zip(axes, scenes.items()):
        for ax, p in zip(axes_row, (2, 4, 8)):
            rows = [row for row in data["rows"] if row["gpus"] == p]
            for y, row in enumerate(rows):
                metrics = ratios(row)
                for key, offset, color in (("train", -0.16, "#0072B2"),
                                           (f"test_{TEST_EPSILON}", 0.16, "#975200")):
                    value = metrics[key]
                    if value is None:
                        ax.annotate("--", (0, y + offset), xytext=(3, 0), textcoords="offset points",
                                    va="center", color=color)
                    else:
                        ax.barh(y + offset, value, height=0.28, color=color)
            ax.set(title=f"{scene.capitalize()} / {p} GPUs", yticks=range(len(rows)),
                   yticklabels=[row["job"] for row in rows], ylim=(len(rows) - 0.5, -0.5))
            ax.axvline(1, color="#555555", linestyle=":", linewidth=0.8)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
    largest = max((ratios(row)[key] or 0 for data in scenes.values() for row in data["rows"]
                   for key in ("train", f"test_{TEST_EPSILON}")), default=1)
    axes[0, 0].set_xlim(0, max(1.1, largest * 1.05))
    for ax in axes[-1]:
        ax.set_xlabel("Predicted matched-quality speedup")
    fig.legend(handles=[Patch(color="#0072B2", label="Train"),
                        Patch(color="#975200", label=f"Test (ε = {TEST_EPSILON} dB)")],
               title="--  Unavailable",
               loc="outside lower center", ncol=2, frameon=False)
    save_figure(fig, out)


def generate(out, g0):
    summary = json.loads((out / "figures/mgpu_summary.json").read_text(encoding="utf-8"))
    scenes = {scene: summary["scenes"][scene] for scene in SCENES if scene in summary["scenes"]}
    measurement_inputs, model_inputs = Inputs(), Inputs()
    speedups = measured_speedups(measurement_inputs, scenes, g0)
    model = build_model(model_inputs, scenes, g0, speedups)
    measured_manifest = measurement_inputs.manifest_entry()
    fitted_manifest = model_inputs.manifest_entry()
    comparison_manifest = {key: sorted(set(measured_manifest[key] + fitted_manifest[key]))
                           for key in measured_manifest}
    manifest = {}
    for name, data, sources in (("tab_mgpu_test_speedup", speedups, measured_manifest),
                                ("mgpu_cost_model", model, comparison_manifest)):
        path = f"figures/{name}.json"
        (out / path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest[path] = sources
    table_name = "tables/tab_mgpu_test_speedup.tex"
    speedup_table(out / table_name, speedups)
    manifest[table_name] = measured_manifest
    for name, plot, sources in (
        ("figures/fig_mgpu_cost_validation.pdf", interval_plot, comparison_manifest),
        ("figures/fig_mgpu_cost_speedup.pdf", speedup_plot, fitted_manifest),
    ):
        generated = bool(model["scenes"])
        if generated:
            plot(out / name, model["scenes"])
        else:
            (out / name).unlink(missing_ok=True)
        manifest[name] = {**sources, "generated": generated}
    return manifest
