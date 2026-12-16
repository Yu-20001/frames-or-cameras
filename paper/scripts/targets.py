"""Comparison of every multi-GPU setting at two fixed quality targets per video.

1. Reference quality. For each video, Q_test and Q_train are the mean held-out colour-corrected
   PSNR and training PSNR over frames 1-49 of the single-GPU emulation of the original schedule
   (2,000 sequential steps, <scene>/seq_50_cc.json).
2. Targets. A (fit and held-out): test >= Q_test - DELTA and train >= Q_train - DELTA. B
   (held-out only): test >= Q_test - DELTA. DELTA is 0.03 dB everywhere. Qualification uses
   unrounded values; the margin of a metric is value - (Q - DELTA).
3. Quality of a setting, from the highest of three sources that exists (QUALITY_SOURCES):
   hardware (a multi-GPU run: a saved model scored offline, eval/H-<F>b<B>_eval.json,
   eval/<video>_Q-*_eval.json or a quality_H-*.json sidecar, or a 50-frame run of the same
   configuration in the first sweep), then multi-process (mgpu/dp.py with gloo ranks on one GPU,
   local_*/<video>_dp_*_hwq.json), then single-GPU emulation of the same schedule (camera
   b<B>N<N>, frame wfcN<N>L<L>, mixed wfcN<N>L<L>b<B>; seed 1). Every source found is kept in the
   setting's ``sources``; only the highest decides qualification. Further emulation seeds
   (<schedule>_50_cc_s<k>.json) do not change a verdict; seed_spread() reports them. A setting
   with no source is left out.
4. Single-GPU baseline, one per video and target, shared by every row. Nothing is extrapolated.
   Candidates are (a) sequential training with fewer steps: quality interpolated linearly in
   log(steps) between emulated budgets, time linearly in steps between measured ones, taking the
   smallest integer step count inside the measured range that meets the target; and (b) a
   measured one-GPU run with several views per step (E-p1-v<V>, E-p1-v<V>-n<n>), with the quality
   of the emulation b<V>N<n>. The baseline is the fastest candidate that meets the target. If no
   candidate does without extrapolating, there is no baseline and no speedup against one GPU.
   One-GPU times come only from p0g1-<video> directories on the same GPU type (A100 80 GB) of
   the repeated campaign and of the target campaign. The original schedule is reported only where
   2,000 sequential steps were themselves timed.
5. Rows. For each split and GPU count: the qualifying measured setting with the shortest mean
   frame interval. If none qualifies, the closest one (largest smallest required margin, then
   shorter interval), marked unmet and without speedups. One row for the best mixed split over
   all F x B and GPU counts, by the same rule. A configuration timed in both campaigns is
   represented by the campaign with more steady-state interval samples; the other is listed in
   the appendix only. The frame-split handoff transport is part of a configuration: queue (through
   host memory, the default) or d2d (GPU to GPU: ``config.transport == "d2d"`` or a D-* job). Runs
   of different transports are never averaged together; both are candidates of their row, and the
   quality of a frame setting does not depend on its transport (the same algorithm), so both share
   the score of the same GPU count, N and L.
6. Speedups divide the baseline time, and the time of the original schedule, by each run's frame
   interval; repetitions give a mean, a sample standard deviation and n. Warm-ups are excluded:
   W-* jobs in the target campaign, the first timed job of each launch in the repeated campaign.
   Frame times are calibrated by the L-head and L-tail loads of a run to the median calibration
   of its own campaign (modal_2026*_tgt* and the repeated runs are kept apart).
7. Parallel efficiency at equal work: P GPUs against one GPU running the same cameras for the
   same number of steps, divided by P.
"""

import math
import re
from statistics import mean, median

import mgpu_figs as mg
import p0
import windows
from make_all import ROOT, display_path, g0_run


SCENES = ("basketball", "juggle")
DELTA = 0.03
TARGETS = {"A": ("test_psnr_cc", "train_psnr"), "B": ("test_psnr_cc",)}
CAMPAIGNS = ("p0", "tgt")
ORIGINAL_STEPS = 2000
# Rows of the main table below the single-GPU baseline: (key, split, GPUs; None for any count).
ROWS = (("camera4", "camera", 4), ("camera8", "camera", 8), ("frame4", "frame", 4),
        ("frame8", "frame", 8), ("mixed4", "mixed", 4), ("mixed8", "mixed", 8))
DELTAS = (0.014, DELTA, 0.046)
# Handoff transports of the frame split; the first is the default of a result without the field.
TRANSPORTS = ("queue", "d2d")
# Fields of a timed setting's key, in sort order after the split.
SETTING_FIELDS = ("split", "gpus", "cameras", "steps", "release", "groups", "transport")
# A camera run this many times slower than another run of the same setting is called out.
SLOW_REPEAT_RATIO = 1.2
VIEW_COUNTS = (2, 4, 8)
SIMULATED_GPUS = (4, 8)
FRAMES = range(1, 50)
# Result file names carry the configuration.
NAMES = {
    "dp": re.compile(r"dp_b(?P<cameras>\d+)N(?P<steps>\d+)_"),
    "ho": re.compile(r"ho_N(?P<steps>\d+)L(?P<release>\d+)_w(?P<gpus>\d+)_"),
    "hy": re.compile(r"hy_N(?P<steps>\d+)L(?P<release>\d+)_f(?P<groups>\d+)b(?P<cameras>\d+)_"),
    "seq": re.compile(r"seq_N(?P<steps>\d+)_w1_"),
}
# Sources of a setting's quality, highest first; the highest one found decides.
QUALITY_SOURCES = ("hardware", "multi-process", "emulated")
# Result names of saved hardware models scored offline: the training run is in the ``source`` field.
EVAL_CAMERA = re.compile(r"params_dp_b(?P<cameras>\d+)N(?P<steps>\d+)_")
EVAL_FRAME = re.compile(r"params_ho_N(?P<steps>\d+)L(?P<release>\d+)_w(?P<gpus>\d+)_")
SEED_FILE = re.compile(r"(?P<schedule>.+)_50_cc_s(?P<seed>\d+)\.json")
SINGLE_SEQUENTIAL = re.compile(r"D-p1-n\d+|[CS]-seq-n\d+")
SINGLE_VIEWS = re.compile(r"E-p1-v\d+(-n\d+)?")
# Emulated schedules: cameras x steps, frame split N/L, mixed N/L with B cameras per group.
CAMERA_SCHEDULE = re.compile(r"b(?P<cameras>\d+)N(?P<steps>\d+)")
FRAME_SCHEDULE = re.compile(r"wfcN(?P<steps>\d+)L(?P<release>\d+)(?:b(?P<cameras>\d+))?")


def emulation(inputs, g0, scene, schedule, seed=1):
    """Frames 1-49 means of one complete emulation run, or None. Seed 1 is the run that carries
    no suffix; seed k >= 2 is <schedule>_50_cc_s<k>.json."""
    path = g0_run(g0, scene, schedule, "" if seed == 1 else f"_s{seed}")
    if not path.is_file():
        inputs.missing.add(display_path(path))
        return None
    result = mg.complete(inputs, path)
    rows = {row["frame"]: row for row in result.get("per_frame", [])}
    if any(f not in rows or any(rows[f].get(m) is None for m in mg.METRICS) for f in FRAMES):
        inputs.missing.add(f"{display_path(path)} (frames 1-49)")
        return None
    return {**{m: mean(rows[f][m] for f in FRAMES) for m in mg.METRICS}, "source": "emulated",
            "schedule": schedule, "seed": seed, "paths": [display_path(path)]}


def margins(quality, reference, delta=DELTA):
    return {m: quality[m] - (reference[m] - delta) for m in mg.METRICS}


def qualifies(quality, reference, target, delta=DELTA):
    found = margins(quality, reference, delta)
    return all(found[m] >= 0 for m in TARGETS[target])


def sequential_curve(inputs, g0, scene):
    """Emulated quality of sequential training by step budget, ascending."""
    budgets = {ORIGINAL_STEPS: "seq"}
    for path in (g0 / scene).glob("seqn*_50_cc.json"):
        match = re.fullmatch(r"seqn([1-9]\d*)_50_cc\.json", path.name)
        if match:
            budgets[int(match[1])] = f"seqn{match[1]}"
    curve = []
    for steps, schedule in sorted(budgets.items()):
        quality = emulation(inputs, g0, scene, schedule)
        if quality:
            curve.append({**quality, "steps": steps})
    return curve


def quality_at(curve, steps):
    """Quality at a step budget, linear in log(steps); None outside the emulated budgets."""
    for point in curve:
        if point["steps"] == steps:
            return {**{m: point[m] for m in mg.METRICS}, "paths": point["paths"]}
    for lo, hi in zip(curve, curve[1:]):
        if lo["steps"] < steps < hi["steps"]:
            weight = math.log(steps / lo["steps"]) / math.log(hi["steps"] / lo["steps"])
            return {**{m: lo[m] + weight * (hi[m] - lo[m]) for m in mg.METRICS},
                    "paths": [*lo["paths"], *hi["paths"]]}
    return None


def first_budget(curve, reference, target, low, high, delta=DELTA):
    """Smallest integer step count in [low, high] whose interpolated quality meets the target."""
    for steps in range(low, high + 1):
        quality = quality_at(curve, steps)
        if quality and qualifies(quality, reference, target, delta):
            return steps
    return None


def load_campaigns(inputs, mgpu):
    """Per scene and campaign: calibrations, jobs and the campaign's reference calibration."""
    scenes = {}
    for campaign in CAMPAIGNS:
        for scene, data in p0.load_runs(inputs, mgpu, campaign).items():
            if scene not in SCENES:
                continue
            every = [c["ms_per_step"] for values in data["calibrations"].values() for c in values]
            if not every:
                inputs.missing.add(f"{scene}: one-GPU calibration of the {campaign} runs")
                continue
            scenes.setdefault(scene, {})[campaign] = {**data, "reference": median(every)}
    return scenes


def transport_of(item):
    """Handoff transport of a frame-split result: ``config.transport``, else d2d for a D-* job,
    else queue."""
    found = item["result"].get("config", {}).get("transport")
    if found:
        return found
    return "d2d" if item["job"].startswith("D-") else TRANSPORTS[0]


def parse_result(item):
    """Configuration encoded in a result file name, with the GPU count and the transport."""
    name = item["path"].name
    kind = name.split("_", 1)[0]
    match = NAMES[kind].match(name)
    if not match:
        return None
    fields = {key: int(value) for key, value in match.groupdict().items()}
    if kind == "dp":
        fields["gpus"] = item["result"]["config"]["ranks"]
    elif kind == "hy":
        fields["gpus"] = fields["groups"] * fields["cameras"]
    elif kind == "seq":
        fields["gpus"] = 1
    transport = transport_of(item) if kind == "ho" else None
    return {"kind": kind, "cameras": 1, "release": None, "groups": None, **fields,
            "transport": transport}


def interval_samples(config, frames_done):
    """Steady-state frame intervals behind one run's reported time."""
    if config["kind"] == "dp":
        # Multi-GPU camera runs average the gaps between trained frames; one-GPU runs average
        # the training time of every trained frame.
        return frames_done - 2 if config["gpus"] > 1 else frames_done - 1
    # The pipeline drops one completion per worker (or group) at each end.
    pipeline = config["groups"] or config["gpus"]
    return frames_done - 2 - 2 * pipeline


def gpu_names(items):
    return sorted({name for item in items
                   for name in item["result"].get("config", {}).get("gpu_names", [])})


def has_separate_warmup(inputs, item):
    """Whether a W-* warm-up job ran before this job in the same launch (the target campaign)."""
    status = inputs.read(item["run"] / "status.json") if inputs is not None else None
    ids = [row.get("id", "") for row in status or []]
    if item["job"] not in ids:
        return None
    return any(i.startswith("W-") for i in ids[:ids.index(item["job"])])


def timed_runs(campaign, data, name, single_gpu=False, inputs=None):
    """Calibrated non-warm-up runs of one job with their configuration and sample count.

    ``warmup_job`` says whether the launch ran a separate W-* warm-up job first (None if its job
    order is unknown); the repeated campaign marks its warm-ups by job order instead.
    """
    found = p0.measured(data, name, data["reference"], single_gpu=single_gpu)
    items = {display_path(i["path"]): i for i in data["jobs"].get(name, [])}
    runs = []
    for row in found:
        item = items[row["path"]]
        config = parse_result(item)
        if row["warmup"] or config is None:
            continue
        runs.append({"path": row["path"], "run": row["run"], "job": item["job"],
                     "campaign": campaign, "config": config, "frame_s": row["frame_s"],
                     "raw_s": row["raw_s"],
                     "calibration_ms_per_step": row["calibration_ms_per_step"],
                     "calibration_paths": row["calibration_paths"],
                     "samples": interval_samples(config, item["result"]["frames_done"]),
                     "warmup_job": has_separate_warmup(inputs, item),
                     "gpu_names": gpu_names([item])})
    return runs


def summarise(runs):
    return {"frame_s": p0.spread(r["frame_s"] for r in runs),
            "raw_s": p0.spread(r["raw_s"] for r in runs),
            "samples": sum(r["samples"] for r in runs),
            "jobs": sorted({r["job"] for r in runs}),
            "gpu_names": sorted({n for r in runs for n in r["gpu_names"]}),
            "runs": runs}


def preferred(found):
    """Of one configuration timed in several campaigns, the one with most interval samples.

    Equal counts keep the target campaign.
    """
    return max(found, key=lambda s: (s["samples"], CAMPAIGNS.index(s["campaign"])))


def first_sweep_quality(earlier, config):
    """Quality of a 50-frame hardware run of the same configuration in the first sweep."""
    if config["split"] == "camera":
        wanted = {"job": f"B-p{config['gpus']}", "kind": "dp", "cameras": config["cameras"],
                  "steps": config["steps"], "adam": "none", "regularizer": "shard", "frames": 50}
    else:
        wanted = {"job": f"C-w{config['gpus']}-L{config['release']}", "kind": "ho",
                  "gpus": config["gpus"], "steps": config["steps"],
                  "release": config["release"], "mode": "compile", "frames": 50}
    for entry in earlier.get("settings", []):
        if any(entry.get(key) != value for key, value in wanted.items()):
            continue
        sources = [s for row in entry["measurements"] for s in row["quality_sources"].values()]
        if (not sources or any(s["kind"] == "simulated" for s in sources)
                or any(entry["stats"][m] is None for m in mg.METRICS)):
            continue
        return {**{m: entry["stats"][m]["mean"] for m in mg.METRICS}, "detail": "run",
                "paths": sorted({s["path"] for row in entry["measurements"]
                                 for s in row["quality_sources"].values()})}
    return None


def frames_mean(inputs, path, rows):
    """Frames 1-49 means of per-frame rows keyed by frame; None (and a note) if any is missing."""
    by_frame = {row["frame"]: row for row in rows}
    if any(f not in by_frame or any(by_frame[f].get(m) is None for m in mg.METRICS)
           for f in FRAMES):
        inputs.missing.add(f"{display_path(path)} (frames 1-49)")
        return None
    return {m: mean(by_frame[f][m] for f in FRAMES) for m in mg.METRICS}


def hardware_scores(inputs, mgpu):
    """Saved multi-GPU models scored offline, by video: camera (cameras, steps) or frame
    (GPUs, steps, release) -> quality. Files modal_*/eval/<video>_<job>_eval.json, whose ``source``
    names the training run (mixed splits, H-*, are read by p0.mixed_quality)."""
    found = {}
    for path in sorted(mgpu.glob("modal_*/eval/*_eval.json")):
        saved = inputs.read(path)
        source = saved.get("source", "")
        camera, frame = EVAL_CAMERA.search(source), EVAL_FRAME.search(source)
        if not (camera or frame) or "seq" not in saved:
            continue
        values = frames_mean(inputs, path, saved.get("per_frame", []))
        if values is None:
            continue
        if camera:
            key = ("camera", int(camera["cameras"]), int(camera["steps"]))
        else:
            key = ("frame", int(frame["gpus"]), int(frame["steps"]), int(frame["release"]))
        found.setdefault(saved["seq"], {}).setdefault(key, {
            **values, "detail": "scored", "paths": [display_path(path)]})
    return found


def multiprocess_scores(inputs, mgpu):
    """Quality of mgpu/dp.py runs with several processes on one machine, by video and camera
    schedule (cameras, steps): files local_*/<video>_dp_*_hwq.json (complete runs only).

    The ranks average gradients over the same views as the camera split on that many GPUs
    (``views_per_rank`` views per rank), so the schedule b<cameras>N<steps> is the same training."""
    found = {}
    for path in sorted(mgpu.glob("local_*/*_hwq.json")):
        saved = inputs.read(path)
        match = CAMERA_SCHEDULE.fullmatch(saved.get("sched", ""))
        if not (saved.get("complete") and match and "seq" in saved):
            continue
        values = frames_mean(inputs, path, saved.get("per_frame", []))
        if values is None:
            continue
        key = ("camera", int(match["cameras"]), int(match["steps"]))
        found.setdefault(saved["seq"], {}).setdefault(key, {
            **values, "detail": f"{saved['config']['ranks']} ranks",
            "paths": [display_path(path)]})
    return found


def choose_quality(found):
    """Rule 3: the quality of the highest source that exists; the others stay in ``sources``.

    ``found`` maps a source of QUALITY_SOURCES to its quality (test and training PSNR, ``paths``,
    ``detail``), or to None. Qualification uses the chosen source alone."""
    available = [kind for kind in QUALITY_SOURCES if found.get(kind)]
    if not available:
        return None
    chosen = found[available[0]]
    return {**chosen, "source": available[0],
            "sources": [{"source": kind, **{m: found[kind][m] for m in mg.METRICS},
                         "detail": found[kind].get("detail"), "paths": found[kind]["paths"]}
                        for kind in available]}


def setting_quality(inputs, g0, scene, config, campaigns, earlier, scores=None):
    """Quality of one timed setting by rule 3. ``scores`` is (hardware, multi-process) by video."""
    if config["split"] == "mixed":
        merged = {"jobs": {}}
        for data in campaigns.values():
            for name, items in data["jobs"].items():
                merged["jobs"].setdefault(name, []).extend(items)
        found = p0.mixed_quality(inputs, merged, g0, scene, config["groups"], config["cameras"],
                                 config["steps"], config["release"])
        if found is None:
            return None
        kind = "emulated" if found["source"] == "emulated" else "hardware"
        return choose_quality({kind: {**found, "detail": found["source"]}})
    hardware, multi = (scores or ({}, {}))
    if config["split"] == "camera":
        key = ("camera", config["cameras"], config["steps"])
        schedule = f"b{config['cameras']}N{config['steps']}"
    else:
        key = ("frame", config["gpus"], config["steps"], config["release"])
        schedule = f"wfcN{config['steps']}L{config['release']}"
    emulated = emulation(inputs, g0, scene, schedule)
    return choose_quality({
        "hardware": hardware.get(scene, {}).get(key) or first_sweep_quality(earlier, config),
        "multi-process": multi.get(scene, {}).get(key),
        "emulated": emulated})


def split_of(name):
    for split, pattern in (("camera", p0.CAMERA), ("frame", p0.FRAME), ("mixed", p0.MIXED)):
        if pattern.fullmatch(name):
            return split
    return None


def multi_gpu_settings(inputs, g0, scene, campaigns, earlier, scores=None):
    """Every timed multi-GPU configuration of both campaigns, with quality and a main flag."""
    grouped = {}
    for campaign, data in campaigns.items():
        for name in sorted(data["jobs"]):
            split = split_of(name)
            if split is None:
                continue
            for run in timed_runs(campaign, data, name, inputs=inputs):
                config = run["config"]
                if config["gpus"] < 2 or (split == "camera" and config["cameras"] != config["gpus"]):
                    continue
                key = (split, config["gpus"], config["cameras"], config["steps"],
                       config["release"], config["groups"], config["transport"])
                grouped.setdefault(key, {}).setdefault(campaign, []).append(run)
    settings = []
    def order(key):
        numbers = tuple(-1 if v is None else v for v in key[1:-1])
        return numbers + key[:1] + (TRANSPORTS.index(key[-1]) if key[-1] else -1,)

    for key in sorted(grouped, key=order):
        config = dict(zip(SETTING_FIELDS, key))
        quality = setting_quality(inputs, g0, scene, config, campaigns, earlier, scores)
        if quality is None:
            inputs.missing.add(f"{scene}: quality of {config}")
            continue
        found = [{**config, "campaign": campaign, "quality": quality, **summarise(runs)}
                 for campaign, runs in grouped[key].items()]
        chosen = preferred(found)
        settings.extend({**s, "main": s is chosen} for s in found)
    return settings


def single_gpu_runs(inputs, g0, scene, campaigns):
    """Measured one-GPU candidates: sequential times by step count, and view batches."""
    sequential, views = {}, {}
    for campaign, data in campaigns.items():
        for name in sorted(data["jobs"]):
            if SINGLE_SEQUENTIAL.fullmatch(name):
                target = sequential
            elif SINGLE_VIEWS.fullmatch(name):
                target = views
            else:
                continue
            for run in timed_runs(campaign, data, name, single_gpu=True):
                config = run["config"]
                if config["gpus"] != 1 or (target is sequential and config["cameras"] != 1):
                    continue
                key = (config["steps"] if target is sequential
                       else (config["cameras"], config["steps"]))
                target.setdefault(key, {}).setdefault(campaign, []).append(run)

    def pick(found):
        return preferred([{"campaign": c, **summarise(runs)} for c, runs in found.items()])

    times = [{"steps": steps, **pick(found)} for steps, found in sorted(sequential.items())]
    batches = []
    for (cameras, steps), found in sorted(views.items()):
        quality = emulation(inputs, g0, scene, f"b{cameras}N{steps}")
        batches.append({"cameras": cameras, "steps": steps, "quality": quality, **pick(found)})
    return times, batches


def baseline(curve, times, batches, reference, target, delta=DELTA):
    """The fastest qualifying single-GPU candidate that needs no extrapolation, or None."""
    candidates = []
    if times:
        points = [{"steps": t["steps"], "frame_s": t["frame_s"]["mean"]} for t in times]
        low, high = points[0]["steps"], points[-1]["steps"]
        steps = first_budget(curve, reference, target, low, high, delta)
        if steps is not None:
            used = [t for t in times if t["steps"] == steps]
            if not used:
                used = [max((t for t in times if t["steps"] < steps), key=lambda t: t["steps"]),
                        min((t for t in times if t["steps"] > steps), key=lambda t: t["steps"])]
            quality = quality_at(curve, steps)
            candidates.append({
                "kind": "sequential", "cameras": 1, "steps": steps,
                "frame_s": mg.interpolate_time(points, steps),
                "quality": {**quality, "source": "emulated"},
                "timed_steps": [t["steps"] for t in used],
                "interpolated": {"quality": steps not in [p["steps"] for p in curve],
                                 "time": len(used) == 2},
                "paths": [r["path"] for t in used for r in t["runs"]],
                "gpu_names": sorted({n for t in used for n in t["gpu_names"]})})
    for batch in batches:
        if batch["quality"] and qualifies(batch["quality"], reference, target, delta):
            candidates.append({
                "kind": "views", "cameras": batch["cameras"], "steps": batch["steps"],
                "interpolated": {"quality": False, "time": False},
                "frame_s": batch["frame_s"]["mean"], "quality": batch["quality"],
                "paths": [r["path"] for r in batch["runs"]], "gpu_names": batch["gpu_names"]})
    if not candidates:
        return None
    best = min(candidates, key=lambda c: c["frame_s"])
    return {**best, "margins": margins(best["quality"], reference, delta),
            "candidates": candidates}


def measured_baseline(curve, times, batches, reference, target, delta=DELTA):
    """For comparison only (the baseline stays rule 4's): the fastest single-GPU candidate whose
    quality and time were both measured at its own step count, nothing interpolated (a sequential
    budget that was emulated and timed, or a timed view batch with its emulation); None if none."""
    emulated = {p["steps"]: p for p in curve}
    candidates = [{"kind": "sequential", "cameras": 1, "steps": t["steps"],
                   "frame_s": t["frame_s"]["mean"], "n": t["frame_s"]["n"],
                   "quality": emulated[t["steps"]],
                   "paths": [r["path"] for r in t["runs"]]}
                  for t in times if t["steps"] in emulated
                  and qualifies(emulated[t["steps"]], reference, target, delta)]
    candidates += [{"kind": "views", "cameras": b["cameras"], "steps": b["steps"],
                    "frame_s": b["frame_s"]["mean"], "n": b["frame_s"]["n"],
                    "quality": b["quality"], "paths": [r["path"] for r in b["runs"]]}
                   for b in batches
                   if b["quality"] and qualifies(b["quality"], reference, target, delta)]
    if not candidates:
        return None
    best = min(candidates, key=lambda c: c["frame_s"])
    return {**best, "margins": margins(best["quality"], reference, delta)}


def select_row(settings, reference, target, split, gpus, delta=DELTA):
    """Rule 5: the fastest qualifying setting, otherwise the closest one marked unmet."""
    found = [s for s in settings if s["main"] and s["split"] == split
             and (gpus is None or s["gpus"] == gpus)]
    if not found:
        return None
    met = [s for s in found if qualifies(s["quality"], reference, target, delta)]
    if met:
        chosen = min(met, key=lambda s: s["frame_s"]["mean"])
    else:
        chosen = max(found, key=lambda s: (
            min(margins(s["quality"], reference, delta)[m] for m in TARGETS[target]),
            -s["frame_s"]["mean"]))
    return {**chosen, "met": bool(met), "margins": margins(chosen["quality"], reference, delta)}


def speedups(row, seconds):
    """Mean and spread of reference seconds over each run's interval; None if either is absent."""
    if row is None or not row["met"] or seconds is None:
        return None
    return p0.spread(seconds / run["frame_s"] for run in row["runs"])


def efficiency(settings, times, batches):
    """Rule 7 for every setting that has a one-GPU run of the same cameras and steps."""
    rows = []
    for setting in settings:
        if not setting["main"]:
            continue
        if setting["cameras"] == 1:
            one = next((t for t in times if t["steps"] == setting["steps"]), None)
        else:
            one = next((b for b in batches
                        if (b["cameras"], b["steps"]) == (setting["cameras"], setting["steps"])),
                       None)
        if one is None:
            continue
        seconds = one["frame_s"]["mean"]
        rows.append({
            **{k: setting[k] for k in ("split", "gpus", "cameras", "steps", "release", "groups",
                                       "transport", "campaign")},
            "one_gpu_s": seconds,
            "speedup": p0.spread(seconds / r["frame_s"] for r in setting["runs"]),
            "efficiency": p0.spread(seconds / r["frame_s"] / setting["gpus"]
                                    for r in setting["runs"]),
            "paths": [r["path"] for r in (*one["runs"], *setting["runs"])]})
    return rows


def met(row):
    return bool(row and row["met"])


def bracket(anchors, steps):
    """The two anchors a value at `steps` is interpolated between (twice the same if exact)."""
    below = max((a for a in anchors if a <= steps), default=None)
    above = min((a for a in anchors if a >= steps), default=None)
    return [below, above]


def delta_sensitivity(curve, times, batches, settings, reference):
    """Rule 9: target B for other common margins delta; one row per delta."""
    rows = []
    for delta in DELTAS:
        one = baseline(curve, times, batches, reference, "B", delta)
        row = select_row(settings, reference, "B", "camera", 4, delta)
        speed = speedups(row, one and one["frame_s"])
        rows.append({
            "delta": delta,
            "baseline": one and {k: one[k] for k in ("kind", "cameras", "steps", "frame_s")},
            "camera4": row and {"met": row["met"], "config": f"{row['cameras']}x{row['steps']}",
                                "frame_s": row["frame_s"]["mean"]},
            "speedup": speed and speed["mean"]})
    return rows


def view_curve(inputs, g0, scene, cameras):
    """Every complete emulation of `cameras` views per step, by step budget, ascending."""
    curve = []
    for path in (g0 / scene).glob(f"b{cameras}N*_50_cc.json"):
        match = CAMERA_SCHEDULE.fullmatch(path.name.removesuffix("_50_cc.json"))
        if not match or int(match["cameras"]) != cameras:
            continue
        quality = emulation(inputs, g0, scene, match[0])
        if quality:
            curve.append({**quality, "steps": int(match["steps"])})
    return sorted(curve, key=lambda point: point["steps"])


def first_view_budget(curve, points, reference, target):
    """Rule 10: smallest integer step count with both an interpolated quality and a time inside
    the measured ranges whose quality meets the target; None if there is none."""
    if not curve or not points:
        return None
    low = min(curve[0]["steps"], points[0]["steps"])
    high = max(curve[-1]["steps"], points[-1]["steps"])
    for steps in range(low, high + 1):
        quality = quality_at(curve, steps)
        seconds = mg.interpolate_time(points, steps)
        if quality and seconds is not None and qualifies(quality, reference, target):
            return steps, seconds
    return None


def view_sensitivity(inputs, g0, scene, batches, reference, row, target="A"):
    """Rule 10: the fixed eight-GPU row against one GPU with 2, 4 or 8 views per step.

    Each row is searched over integer step counts and is *measured* where its step count was both
    timed and emulated (``quality_measured`` and ``time_measured``), else interpolated in what is
    missing. The eight-GPU side is not re-tuned.
    """
    if not met(row):
        return []
    rows = []
    for cameras in VIEW_COUNTS:
        points = sorted(({"steps": b["steps"], "frame_s": b["frame_s"]["mean"]}
                         for b in batches if b["cameras"] == cameras),
                        key=lambda point: point["steps"])
        curve = view_curve(inputs, g0, scene, cameras)
        found = first_view_budget(curve, points, reference, target)
        if found is None:
            rows.append({"cameras": cameras, "steps": None})
            continue
        steps, seconds = found
        quality_steps = bracket([p["steps"] for p in curve], steps)
        time_steps = bracket([p["steps"] for p in points], steps)
        rows.append({
            "cameras": cameras, "steps": steps, "frame_s": seconds,
            "speedup": speedups(row, seconds)["mean"],
            "quality_steps": quality_steps, "time_steps": time_steps,
            # Both measured: this very step count was emulated and timed, nothing interpolated.
            "quality_measured": quality_steps[0] == quality_steps[1],
            "time_measured": time_steps[0] == time_steps[1],
            "paths": [r["path"] for b in batches if b["cameras"] == cameras
                      and b["steps"] in bracket([p["steps"] for p in points], steps)
                      for r in b["runs"]]})
    return rows


def measured_view_baseline(batches, reference, row, target="A"):
    """The headline conservative baseline: the fastest multi-view single-GPU setting whose time
    *and* quality were both measured (a timed run and an emulation of the same views and steps)
    and which meets the target; None if there is none or the eight-GPU row does not qualify.

    Nothing is interpolated, so a measured point is never replaced by a faster interpolated one
    here; that search stays in ``view_sensitivity`` as a sensitivity.
    """
    if not met(row):
        return None
    found = [b for b in batches
             if b["quality"] and qualifies(b["quality"], reference, target)]
    if not found:
        return None
    best = min(found, key=lambda b: b["frame_s"]["mean"])
    seconds = best["frame_s"]["mean"]
    return {"cameras": best["cameras"], "steps": best["steps"], "frame_s": seconds,
            "speedup": speedups(row, seconds)["mean"], "basis": "measured",
            "paths": [r["path"] for r in best["runs"]]}


def direct_comparison(data, target):
    """Rule 8: at each GPU count where both pure splits qualify, frame interval over camera one.

    Unrounded calibrated means; the same ratio of raw means is kept to check the order.
    """
    rows = data["targets"][target]["rows"]
    found = []
    for gpus in (4, 8):
        camera, frame = rows[f"camera{gpus}"], rows[f"frame{gpus}"]
        if not (met(camera) and met(frame)):
            continue
        ratio = frame["frame_s"]["mean"] / camera["frame_s"]["mean"]
        raw = frame["raw_s"]["mean"] / camera["raw_s"]["mean"]
        found.append({
            "gpus": gpus, "target": target, "ratio": ratio, "raw_ratio": raw,
            "same_order": (ratio > 1) == (raw > 1),
            "camera": {k: camera[k] for k in ("cameras", "steps", "release")} | {"split": "camera"}
                      | {"frame_s": camera["frame_s"]["mean"], "raw_s": camera["raw_s"]["mean"]},
            "frame": {k: frame.get(k) for k in ("cameras", "steps", "release", "transport")}
                     | {"split": "frame"}
                     | {"frame_s": frame["frame_s"]["mean"], "raw_s": frame["raw_s"]["mean"]},
            "frame_runs": [{k: r[k] for k in ("path", "frame_s", "raw_s", "samples")}
                           for r in frame.get("runs", [])],
            "camera_samples": [r["samples"] for r in camera.get("runs", [])],
            "camera_runs": [{k: r[k] for k in ("path", "frame_s", "raw_s")}
                            for r in camera.get("runs", [])]})
    return found


def direct_windows(inputs, scene, direct, target):
    """Add to each same-GPU-count cell the frame split's two sampling windows.

    ``central`` is the main analysis (handoff.py's rule: first and last P completions dropped);
    ``all`` averages every adjacent completion of each run. Camera runs keep their window, so the
    camera interval is the same in both ratios.
    """
    for cell in direct:
        rows = cell["frame_runs"]
        found = windows.frame_windows(ROOT, rows, cell["gpus"])
        if found is None:
            inputs.missing.add(f"{scene}: events of the P={cell['gpus']} frame-split runs")
            cell["windows"] = None
            continue
        camera_s = cell["camera"]["frame_s"]
        medians = [windows.camera_median(inputs.read(ROOT / r["path"]), r)
                   for r in cell["camera_runs"]]
        camera_median_s = (None if not medians or any(m is None for m in medians)
                           else windows.mean(medians))
        cell["windows"] = {
            **found, "camera_samples": cell["camera_samples"], "camera_median_s": camera_median_s,
            "ratio": windows.window_ratios(found, camera_s, camera_median_s),
            "ratio_sd": windows.window_ratio_spreads(found, camera_s, camera_median_s)}
    return direct


def frame_stalls(inputs, settings, gpus=8):
    """Windows and host-side stalls of every timed frame-split setting on `gpus` GPUs.

    Both the setting of the main table and the ones listed in the appendix only, so the short
    and the long run of the same configuration are both reported. Only handoffs through host memory
    (queue): the stalls are host-side; the GPU-to-GPU runs are compared in transport_comparison.
    """
    found = []
    for s in settings:
        if s["split"] != "frame" or s["gpus"] != gpus or s["transport"] != TRANSPORTS[0]:
            continue
        runs = []
        for run in s["runs"]:
            path = windows.events_path(ROOT / run["path"])
            if not path.is_file():
                inputs.missing.add(display_path(path))
                continue
            runs.append({"path": run["path"], "job": run["job"], "run": run["run"],
                         "warmup_job": run.get("warmup_job"), "frame_s": run["frame_s"],
                         "raw_s": run["raw_s"], **windows.stalls(path)})
        found.append({"gpus": gpus, "steps": s["steps"], "release": s["release"],
                      "transport": s["transport"], "campaign": s["campaign"],
                      "main": s["main"], "jobs": s["jobs"], "n": len(s["runs"]),
                      "frame_s": s["frame_s"], "runs": runs,
                      "windows": windows.frame_windows(ROOT, s["runs"], gpus)})
    return found


def slow_repeats(settings, ratio=SLOW_REPEAT_RATIO):
    """Camera settings with several runs whose slowest raw interval is >= `ratio` times the others'.

    The slower run keeps its calibrated interval, raw interval and ``load_wait_s`` (its host-side
    wait for decoded images), with the other runs' values beside it. No run is dropped.
    """
    found = []
    for s in settings:
        if s["split"] != "camera" or len(s["runs"]) < 2:
            continue
        slowest = max(s["runs"], key=lambda r: r["raw_s"])
        others = [r for r in s["runs"] if r is not slowest]
        if slowest["raw_s"] < ratio * min(r["raw_s"] for r in others):
            continue
        found.append({"gpus": s["gpus"], "cameras": s["cameras"], "steps": s["steps"],
                      "campaign": s["campaign"], "main": s["main"],
                      "slow": {k: slowest[k] for k in ("path", "job", "frame_s", "raw_s")},
                      "others": [{k: r[k] for k in ("path", "job", "frame_s", "raw_s")}
                                 for r in others]})
    return found


def only_transport(settings, transport):
    """The settings without a transport (camera, mixed) and the frame settings of `transport`."""
    return [s for s in settings if s["transport"] in (None, transport)]


def queue_only_direct(settings, reference, target="B"):
    """Rule 8 with the frame split limited to the queue transport (host memory), as before the
    GPU-to-GPU handoff was timed: the frame-over-camera ratio of each GPU count."""
    kept = only_transport(settings, TRANSPORTS[0])
    rows = {key: select_row(kept, reference, target, split, gpus)
            for key, split, gpus in ROWS if split in ("camera", "frame")}
    return direct_comparison({"targets": {target: {"rows": rows}}}, target)


def transport_runs(inputs, setting):
    """Per run of one frame setting: handoff medians and host-side stall counts from its events."""
    found = []
    for run in setting["runs"]:
        path = windows.events_path(ROOT / run["path"])
        if not path.is_file():
            inputs.missing.add(display_path(path))
            continue
        stall = windows.stalls(path)
        found.append({"path": run["path"], "job": run["job"], "frame_s": run["frame_s"],
                      **windows.handoff_medians(path), "stalls": len(stall["stalls"]),
                      "pauses": len(stall["pauses_s"])})
    return found


def transport_comparison(inputs, settings):
    """Every frame setting (GPUs, N, L) timed with both transports: per transport the interval of
    its main campaign, the mean over runs of each run's median handoff send and receive time, and
    the host-side stalls and pauses summed over runs (windows.stalls). ``speedup`` is the queue
    interval over the d2d one."""
    by_config = {}
    for s in settings:
        if s["split"] == "frame" and s["main"]:
            by_config.setdefault((s["gpus"], s["steps"], s["release"]), {})[s["transport"]] = s
    found = []
    for (gpus, steps, release), sides in sorted(by_config.items()):
        if set(sides) != set(TRANSPORTS):
            continue
        entry = {"gpus": gpus, "steps": steps, "release": release}
        for transport in TRANSPORTS:
            s = sides[transport]
            runs = transport_runs(inputs, s)

            def average(key, runs=runs):
                values = [r[key] for r in runs if r[key] is not None]
                return sum(values) / len(values) if values and len(values) == len(runs) else None

            entry[transport] = {
                "campaign": s["campaign"], "jobs": s["jobs"], "frame_s": s["frame_s"],
                "send_ms": average("send_ms"), "recv_ms": average("recv_ms"),
                "stalls": sum(r["stalls"] for r in runs), "pauses": sum(r["pauses"] for r in runs),
                "runs": runs}
        entry["speedup"] = (entry["queue"]["frame_s"]["mean"]
                            / entry["d2d"]["frame_s"]["mean"])
        found.append(entry)
    return found


def eleven_cells(direct, queue_direct):
    """Per GPU count with both pure splits qualifying at target B: the frame-over-camera ratio with
    the frame split limited to the queue transport and with both transports (rule 8 as it stands),
    and the transport of the frame setting that now represents the row."""
    before = {c["gpus"]: c for c in queue_direct}
    return [{"gpus": c["gpus"], "ratio": c["ratio"], "transport": c["frame"]["transport"],
             "queue_ratio": before[c["gpus"]]["ratio"] if c["gpus"] in before else None}
            for c in direct]


def interval_variant(inputs, one, rows):
    """Single-GPU view-batch baseline with its time taken from ``timing.frame_interval_s``.

    The baseline of a view batch is the mean training time of the frames after the first
    (``per_frame[].seconds``); the multi-GPU camera runs report the mean gap between adjacent
    completions. Here the baseline numerator is replaced by the run's own adjacent-completion
    interval, keeping its calibration factor. None unless the baseline is one timed view-batch run.
    """
    if not one or one["kind"] != "views" or len(one["paths"]) != 1:
        return None
    path = ROOT / one["paths"][0]
    if not path.is_file():
        inputs.missing.add(display_path(path))
        return None
    result = inputs.read(path)
    seconds = [f["seconds"] for f in result["per_frame"] if f.get("seconds") is not None]
    interval = result["timing"].get("frame_interval_s")
    if not seconds or interval is None:
        return None
    train_mean = sum(seconds) / len(seconds)
    alternative = one["frame_s"] * interval / train_mean
    return {"train_mean_s": train_mean, "train_frames": len(seconds), "interval_s": interval,
            "frame_s": alternative, "path": one["paths"][0],
            "speedups": {key: speedups(row, alternative) for key, row in rows.items()
                         if row is not None and row.get("met")}}


def timed_keys(settings):
    """Timed configurations without their transport (emulation has no transport)."""
    return {(s["split"], s["gpus"], s["cameras"], s["steps"], s["release"], s["groups"])
            for s in settings}


def quality_only(inputs, g0, scene, reference, settings):
    """Rule 11: emulated camera schedules on 4 or 8 views shorter than any timed camera setting.

    They are shown with quality alone; no time is given to them.
    """
    steps_timed = [s["steps"] for s in settings if s["split"] == "camera"]
    if not steps_timed:
        return []
    found = []
    for path in sorted((g0 / scene).glob("b*N*_50_cc.json")):
        match = CAMERA_SCHEDULE.fullmatch(path.name.removesuffix("_50_cc.json"))
        if not match:
            continue
        cameras, steps = int(match["cameras"]), int(match["steps"])
        if (cameras not in SIMULATED_GPUS or steps >= min(steps_timed)
                or ("camera", cameras, cameras, steps, None, None) in timed_keys(settings)):
            continue
        quality = emulation(inputs, g0, scene, match[0])
        if quality:
            found.append({"cameras": cameras, "steps": steps, "schedule": match[0],
                          "margins": margins(quality, reference),
                          "meets": {t: qualifies(quality, reference, t) for t in TARGETS},
                          "paths": quality["paths"]})
    return sorted(found, key=lambda c: (c["steps"], c["cameras"]))


def simulated_settings(inputs, g0, scene, reference, settings):
    """Rule 5, markers: emulated schedules of 4 or 8 GPUs that no timed setting corresponds to."""
    timed = timed_keys(settings)
    found = []
    for path in sorted((g0 / scene).glob("*_50_cc.json")):
        name = path.name.removesuffix("_50_cc.json")
        camera, frame = CAMERA_SCHEDULE.fullmatch(name), FRAME_SCHEDULE.fullmatch(name)
        if camera:
            cameras, steps = int(camera["cameras"]), int(camera["steps"])
            key = ("camera", cameras, cameras, steps, None, None)
        elif frame:
            steps, release = int(frame["steps"]), int(frame["release"])
            groups, cameras = round(steps / release), int(frame["cameras"] or 1)
            key = (("mixed", groups * cameras, cameras, steps, release, groups) if frame["cameras"]
                   else ("frame", groups, 1, steps, release, None))
        else:
            continue
        if key[1] not in SIMULATED_GPUS or key in timed or name in p0.MIXED_EMULATION.values():
            continue
        quality = emulation(inputs, g0, scene, name)
        if quality:
            found.append({
                **dict(zip(("split", "gpus", "cameras", "steps", "release", "groups"), key)),
                "schedule": name, "margins": margins(quality, reference),
                "meets": {t: qualifies(quality, reference, t) for t in TARGETS}})
    return found


def schedule_config(schedule):
    """Split, cameras, steps and release of an emulation file name (sequential: one camera)."""
    sequential = re.fullmatch(r"seqn(\d+)", schedule)
    if sequential:
        return {"split": "sequential", "cameras": 1, "steps": int(sequential[1]), "release": None}
    camera, frame = CAMERA_SCHEDULE.fullmatch(schedule), FRAME_SCHEDULE.fullmatch(schedule)
    if camera:
        return {"split": "camera", "cameras": int(camera["cameras"]),
                "steps": int(camera["steps"]), "release": None}
    if frame:
        return {"split": "mixed" if frame["cameras"] else "frame",
                "cameras": int(frame["cameras"] or 1), "steps": int(frame["steps"]),
                "release": int(frame["release"])}
    return None


def seed_spread(inputs, g0, scene, reference):
    """Emulation of every schedule that was run with more than one camera-order seed.

    Seed 1 is <schedule>_50_cc.json, seed k >= 2 <schedule>_50_cc_s<k>.json (found by glob, so
    seeds that arrive later join). Per schedule and metric the mean, minimum and maximum over the
    seeds, and how many seeds meet each target. A verdict is not changed by this (rule 3).
    """
    seeds = {}
    for path in sorted((g0 / scene).glob("*_50_cc_s*.json")):
        match = SEED_FILE.fullmatch(path.name)
        if match and schedule_config(match["schedule"]):
            seeds.setdefault(match["schedule"], set()).add(int(match["seed"]))
    found = []
    for schedule, extra in seeds.items():
        runs = [(1, emulation(inputs, g0, scene, schedule))]
        runs += [(k, emulation(inputs, g0, scene, schedule, k)) for k in sorted(extra)]
        runs = [(k, q) for k, q in runs if q]
        if len(runs) < 2:
            continue
        stats = {m: {"mean": mean(q[m] for _, q in runs), "min": min(q[m] for _, q in runs),
                     "max": max(q[m] for _, q in runs), "values": [q[m] for _, q in runs]}
                 for m in mg.METRICS}
        found.append({
            **schedule_config(schedule), "schedule": schedule, "seeds": [k for k, _ in runs],
            "stats": stats,
            "meets": {t: sum(qualifies(q, reference, t) for _, q in runs) for t in TARGETS},
            "paths": [p for _, q in runs for p in q["paths"]]})
    order = {"sequential": 0, "camera": 1, "frame": 2, "mixed": 3}
    return sorted(found, key=lambda e: (order[e["split"]], e["cameras"], e["steps"]))


def simulation_meets(data, target, split, gpus):
    """Whether an emulated schedule of this split and GPU count without timing meets the target."""
    return any(c["meets"][target] for c in data["simulated"]
               if c["split"] == split and c["gpus"] == gpus)


def slow_repeats_with_load(inputs, found):
    """Add each run's ``load_wait_s`` and ``decode_s`` (maximum over ranks, as the result saves)."""
    for entry in found:
        for run in (entry["slow"], *entry["others"]):
            timing = inputs.read(ROOT / run["path"]).get("timing", {})
            run["load_wait_s"], run["decode_s"] = timing.get("load_wait_s"), timing.get("decode_s")
    return found


def analyse_scene(inputs, g0, scene, campaigns, earlier, scores=None):
    reference = emulation(inputs, g0, scene, "seq")
    if reference is None:
        return None
    curve = sequential_curve(inputs, g0, scene)
    settings = multi_gpu_settings(inputs, g0, scene, campaigns, earlier, scores)
    times, batches = single_gpu_runs(inputs, g0, scene, campaigns)
    original = next((t for t in times if t["steps"] == ORIGINAL_STEPS), None)
    original_s = original and original["frame_s"]["mean"]
    targets = {}
    for target in TARGETS:
        one = baseline(curve, times, batches, reference, target)
        if one is None:
            inputs.missing.add(f"{scene}: single-GPU baseline of target {target}")
        rows = {}
        for key, split, gpus in ROWS:
            row = select_row(settings, reference, target, split, gpus)
            if row is None:
                inputs.missing.add(f"{scene}: no timed {split} setting"
                                   + (f" on {gpus} GPUs" if gpus else ""))
            else:
                row["speedup"] = speedups(row, one and one["frame_s"])
                row["speedup_original"] = speedups(row, original_s)
            rows[key] = row
        measured_one = measured_baseline(curve, times, batches, reference, target)
        if measured_one is not None:
            measured_one["speedups"] = {key: speedups(row, measured_one["frame_s"])
                                        for key, row in rows.items() if met(row)}
        targets[target] = {
            "baseline": one, "rows": rows, "measured_baseline": measured_one,
            "baseline_interval_variant": interval_variant(
                inputs, one, rows),
            "emulated_minimum_steps": first_budget(curve, reference, target, curve[0]["steps"],
                                                   curve[-1]["steps"])}
    if original is None:
        inputs.missing.add(f"{scene}: timed {ORIGINAL_STEPS}-step sequential run")
    direct = {t: direct_windows(inputs, scene, direct_comparison({"targets": targets}, t), t)
              for t in TARGETS}
    return {
        "reference": reference, "delta": DELTA, "targets": targets, "settings": settings,
        "sequential_curve": curve, "sequential_times": times, "view_batches": batches,
        "original": original and {**original, "quality": reference},
        "efficiency": efficiency(settings, times, batches),
        "direct": direct,
        "delta_sensitivity": delta_sensitivity(curve, times, batches, settings, reference),
        "view_sensitivity": view_sensitivity(inputs, g0, scene, batches, reference,
                                             targets["A"]["rows"]["camera8"]),
        "measured_views": measured_view_baseline(batches, reference,
                                                 targets["A"]["rows"]["camera8"]),
        "quality_only": quality_only(inputs, g0, scene, reference, settings),
        "simulated": simulated_settings(inputs, g0, scene, reference, settings),
        "seed_spread": seed_spread(inputs, g0, scene, reference),
        "frame_stalls": frame_stalls(inputs, settings),
        "transports": transport_comparison(inputs, settings),
        "eleven": eleven_cells(direct["B"], queue_only_direct(settings, reference)),
        "slow_repeats": slow_repeats_with_load(inputs, slow_repeats(settings)),
        "reference_calibration_ms_per_step": {c: d["reference"] for c, d in campaigns.items()},
    }


def analyse(inputs, mgpu, g0, summary):
    campaigns = load_campaigns(inputs, mgpu)
    scores = (hardware_scores(inputs, mgpu), multiprocess_scores(inputs, mgpu))
    scenes = {}
    for scene in SCENES:
        earlier = summary.get("scenes", {}).get(scene, {})
        result = analyse_scene(inputs, g0, scene, campaigns.get(scene, {}), earlier, scores)
        if result:
            scenes[scene] = result
    return scenes
