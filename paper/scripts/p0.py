"""Repeated runs on one GPU type, including mixed splits, read when they exist.

These runs live in result directories named modal_2026112[89]* or modal_202612*. They stay out of
the earlier analysis (and so out of the cost model). Without them, every function here returns an
empty result and the paper keeps its earlier numbers. Directories named modal_2026*_tgt* hold the
fixed-target campaign: nothing in this module's analysis reads them (load_runs excludes them
unless asked), so they never enter the calibration median of the repeated runs.

Rules applied to the timed multi-GPU jobs (camera, frame, mixed, and profile jobs):

* Warm-up. Each launch (one run directory) compiles from a cold cache in its first timed job. The
  first timed job in the order of that directory's status.json is the warm-up; it is reported on its
  own and never enters a mean. If a launch was resumed and that job was skipped, the first timed job
  that actually ran is a warm-up too. A directory whose status.json does not list its timed jobs
  contributes no timing. One-GPU baseline jobs are not repeated and are not affected.
* Baselines. Single-GPU times come only from the directories named p0g1-<sequence>: D-p1-n62 and
  C-seq-n125/250/500 (time against steps) and E-p1-v4/v8 (one GPU, several views per step). A
  sequence lacking any point of the time curve gets no rows; earlier runs are never mixed in.
  Quality curves stay those of the earlier single-GPU emulation.
* L-head and L-tail only provide the time per step that calibrates a launch.
* Mixed quality comes from eval/H-<F>b<B>_eval.json (the saved hardware model, scored offline).
"""

import json
import re
from statistics import mean, median, stdev

import cost_model as cm
import mgpu_figs as mg
from make_all import ROOT, display_path, g0_run


SCENES = ("basketball", "juggle")
# Timed multi-GPU jobs; a trailing -r<k> numbers the repetition. TA-, TB-, S-seq and -long names
# (TB-w<P>-N<N>-L<L>: the frame split with its own step budget) belong to the fixed-target campaign.
CAMERA = re.compile(r"(?:T|TA|TB)-p(\d+)(?:-n\d+)?")
# D-*: the same frame-split jobs with the snapshot handed off GPU to GPU (--transport d2d).
FRAME = re.compile(r"(?:CT|TA|TB|D)-w(\d+)-(?:N\d+-)?L(\d+)(?:-long)?")
MIXED = re.compile(r"HT-f(\d+)b(\d+)")
SEQUENTIAL = re.compile(r"[CS]-seq-n\d+")
VIEWS = (2, 4, 8)
# Fixed one-GPU load run first and last in a launch (experiments/mgpu/bench, plan p0).
LOAD_JOBS = ("L-head", "L-tail")
PROFILE = re.compile(r"T-p(\d+)-prof-(pf|nopf)")
# One-GPU directory prefix and the jobs that form its time-versus-steps curve.
SINGLE_GPU = "p0g1-"
TIME_CURVE = ("D-p1-n62", "C-seq-n125", "C-seq-n250", "C-seq-n500")
FIXED_WORK_GPUS = (4, 8)
QUALITY_FRAMES = range(1, 50)
# Emulated mixed schedules whose step budget differs from the hardware run, by (F, B).
MIXED_EMULATION = {(4, 2): "wfcN250L62b2"}


def load_runs(inputs, mgpu, campaign="p0"):
    """Complete results and one-GPU calibrations of one campaign's runs, by scene.

    The campaign is "p0" (repeated measurements, warm-ups marked by job order) or "tgt" (fixed
    quality targets, whose warm-ups are separate W-* jobs that match no timed pattern).
    """
    scenes = {}
    for run in sorted(p for p in mgpu.glob("modal_*/*") if p.is_dir() and mg.is_p0_run(p)
                      and mg.is_target_run(p) == (campaign == "tgt")):
        for path in sorted(run.rglob("*.json")):
            if not path.name.startswith(("dp_", "ho_", "seq_", "hy_")):
                continue
            result = mg.complete(inputs, path)
            if not result:
                continue
            seq = result.get("seq", path.parent.name)
            data = scenes.setdefault(seq, {"calibrations": {}, "jobs": {}})
            job = path.stem.rsplit("_", 1)[-1]
            if job in LOAD_JOBS or "calib" in str(path.relative_to(run)):
                ms = result.get("timing", {}).get("ms_per_step")
                if ms and result.get("config", {}).get("ranks") == 1:
                    data["calibrations"].setdefault(run, []).append(
                        {"path": display_path(path), "ms_per_step": ms})
                continue
            name, repeat = re.fullmatch(r"(.*?)(?:-r(\d+))?", job).groups()
            data["jobs"].setdefault(name, []).append(
                {"run": run, "path": path, "job": job, "repeat": int(repeat or 1),
                 "result": result, "warmup": False})
    if campaign == "p0":
        for data in scenes.values():
            mark_warmups(inputs, data)
    return scenes


def timed_job(job):
    """Whether a job id names a timed multi-GPU job, repetition suffix included."""
    name = re.sub(r"-r\d+$", "", job)
    return any(p.fullmatch(name) for p in (CAMERA, FRAME, MIXED, PROFILE)) and name != "T-p1"


def warmup_jobs(status):
    """Job ids of one launch that compiled from a cold cache (see the module docstring)."""
    timed = [row for row in status if timed_job(row.get("id", ""))]
    ran = [row for row in timed if not row.get("skipped")]
    return {row["id"] for row in (*timed[:1], *ran[:1])}


def mark_warmups(inputs, data):
    for name, items in data["jobs"].items():
        kept = []
        for item in items:
            if not timed_job(item["job"]):
                kept.append(item)
                continue
            path = item["run"] / "status.json"
            status = inputs.read(path) or []
            if item["job"] not in {row.get("id") for row in status}:
                inputs.missing.add(f"{display_path(path)} (job order of {item['job']})")
                continue
            item["warmup"] = item["job"] in warmup_jobs(status)
            kept.append(item)
        data["jobs"][name] = kept


def frame_seconds(name, result):
    """Frame time with the same definition as the earlier analysis for each kind of job."""
    timing = result.get("timing", {})
    if CAMERA.fullmatch(name):
        return None if timing.get("interval_biased") else timing.get("frame_interval_s")
    if FRAME.fullmatch(name) or MIXED.fullmatch(name):
        return timing.get("frame_interval_s")
    if SEQUENTIAL.fullmatch(name):
        value = timing.get("frame_interval_median_s")
        return value if value is not None else timing.get("frame_interval_s")
    return mg.frames_mean(result, "seconds")


def measured(data, name, reference, single_gpu=False):
    """Raw and calibrated frame times of one job, one entry per run, warm-ups flagged.

    With single_gpu, only runs of a one-GPU baseline directory are read.
    """
    rows = []
    for item in sorted(data["jobs"].get(name, []), key=lambda i: (i["repeat"], str(i["path"]))):
        if single_gpu and not item["run"].name.startswith(SINGLE_GPU):
            continue
        raw = frame_seconds(name, item["result"])
        calibrations = data["calibrations"].get(item["run"], [])
        if raw is None or not calibrations:
            continue
        calibration = median(c["ms_per_step"] for c in calibrations)
        extra = {}
        timing = item["result"].get("timing", {})
        if FRAME.fullmatch(name) and timing.get("handoff_ms"):
            workers = item["result"]["config"]["workers"]
            median_s = timing.get("frame_interval_median_s")
            extra = {"handoff_ms": timing["handoff_ms"], "raw_median_s": median_s,
                     "median_s": mg.normalize_time(median_s, calibration, reference),
                     # Frames 1..frames-1 are trained; W completions are dropped at each end.
                     "interval_count": item["result"]["frames_done"] - 2 - 2 * workers}
        rows.append({**extra, "path": display_path(item["path"]), "run": item["run"].name,
                     "repeat": item["repeat"], "warmup": item["warmup"], "raw_s": raw,
                     "calibration_ms_per_step": calibration,
                     "calibration_paths": [c["path"] for c in calibrations],
                     "frame_s": mg.normalize_time(raw, calibration, reference),
                     "ms_per_step": item["result"].get("timing", {}).get("ms_per_step")})
    return rows


def single_gpu_baselines(data, earlier, reference):
    """Time-versus-steps curve and one-GPU multi-view candidates from the same GPU type.

    The curve is None unless every point of it was measured in a p0g1 directory.
    """
    times = []
    for name in TIME_CURVE:
        found = measured(data, name, reference, single_gpu=True)
        if not found:
            return None, []
        times.append({"steps": int(name.rsplit("n", 1)[1]),
                      "frame_s": mean(r["frame_s"] for r in found), "path": found[0]["path"]})

    multiview = []
    for candidate in cm.camera_baselines(earlier["settings"]):
        if candidate["cameras"] not in VIEWS or any(c["kind"] == candidate["kind"] for c in multiview):
            continue
        found = measured(data, candidate["kind"], reference, single_gpu=True)
        if found:
            multiview.append({**candidate, "frame_s": mean(r["frame_s"] for r in found),
                              "timing_paths": [r["path"] for r in found],
                              "timing_calibration_paths": found[0]["calibration_paths"]})
    return sorted(times, key=lambda p: p["steps"]), multiview


def earlier_quality(earlier, job):
    entry = next((e for e in earlier["settings"] if e["job"] == job), None)
    if entry is None or any(entry["stats"][m] is None for m in mg.METRICS):
        return None
    return {**{m: entry["stats"][m]["mean"] for m in mg.METRICS}, "source": "earlier run",
            "paths": sorted({s["path"] for row in entry["measurements"]
                             for s in row["quality_sources"].values()})}


def mixed_quality(inputs, data, g0, scene, groups, batch, steps, release):
    """Saved-model scores of the matching hardware run, otherwise single-GPU emulation."""
    name = f"H-f{groups}b{batch}"
    for folder in sorted({item["run"].parent for item in data["jobs"].get(f"HT-f{groups}b{batch}", [])}):
        scored = offline_scores(inputs, folder / "eval" / f"{name}_eval.json", scene, steps, release)
        if scored:
            values = {m: mean(row[m] for row in scored["rows"]) for m in mg.METRICS}
            return {**values, "source": "scored", "paths": [scored["path"]]}
    for item in data["jobs"].get(name, []):
        for folder in (item["path"].parent, item["run"]):
            sidecar = folder / f"quality_{name}.json"
            if sidecar.is_file():
                saved = inputs.read(sidecar)
                values = {m: mg.frames_mean(saved, m) for m in mg.METRICS}
                if saved.get("seq", scene) == scene and all(v is not None for v in values.values()):
                    return {**values, "source": "measured", "paths": [display_path(sidecar)]}
    schedule, path = emulated_schedule(g0, scene, groups, batch, steps, release)
    result = mg.complete(inputs, path)
    values = {m: mg.frames_mean(result, m, last=49) for m in mg.METRICS}
    if any(v is None for v in values.values()):
        return None
    return {**values, "source": "emulated", "schedule": schedule, "paths": [display_path(path)]}


def offline_scores(inputs, path, scene, steps, release):
    """Frames 1-49 of a hardware model scored offline, or None if absent or not that run."""
    if not path.is_file():
        return None
    saved = inputs.read(path)
    rows = {row["frame"]: row for row in saved.get("per_frame", [])}
    if (saved.get("seq") != scene or f"_N{steps}L{release}_" not in saved.get("source", "")
            or any(f not in rows or any(rows[f].get(m) is None for m in mg.METRICS)
                   for f in QUALITY_FRAMES)):
        inputs.missing.add(f"{display_path(path)} (incomplete or mismatched quality)")
        return None
    return {"path": display_path(path), "rows": [rows[f] for f in QUALITY_FRAMES]}


def emulated_schedule(g0, scene, groups, batch, steps, release):
    schedule = f"wfcN{steps}L{release}b{batch}"
    path = g0_run(g0, scene, schedule)
    if not path.is_file():
        schedule = MIXED_EMULATION.get((groups, batch), schedule)
        path = g0_run(g0, scene, schedule)
    return schedule, path


def hardware_check(inputs, data, g0, scene):
    """Per-frame difference, hardware minus emulation, of every mixed model scored offline."""
    checks = []
    for name in sorted(data["jobs"]):
        mixed = MIXED.fullmatch(name)
        if not mixed or not data["jobs"][name]:
            continue
        groups, batch = int(mixed[1]), int(mixed[2])
        config = data["jobs"][name][0]["result"]["config"]
        folder = data["jobs"][name][0]["run"].parent
        scored = offline_scores(inputs, folder / "eval" / f"H-f{groups}b{batch}_eval.json", scene,
                                config["N"], config["L"])
        schedule, path = emulated_schedule(g0, scene, groups, batch, config["N"], config["L"])
        emulated = {row["frame"]: row for row in mg.complete(inputs, path).get("per_frame", [])}
        if not scored or any(f not in emulated for f in QUALITY_FRAMES):
            continue
        row = {"scene": scene, "groups": groups, "cameras": batch, "steps": config["N"],
               "schedule": schedule, "paths": [scored["path"], display_path(path)]}
        for metric in mg.METRICS:
            delta = [r[metric] - emulated[r["frame"]][metric] for r in scored["rows"]]
            row[metric] = {"hardware": mean(r[metric] for r in scored["rows"]),
                           "emulated": mean(emulated[f][metric] for f in QUALITY_FRAMES),
                           "mean_difference": mean(delta),
                           "max_frame_difference": max(map(abs, delta))}
        checks.append(row)
    return checks


def spread(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None, "n": len(values)}


def analyse_row(scene, name, found, warmups, quality, earlier, times, multiview):
    camera, frame, mixed = (p.fullmatch(name) for p in (CAMERA, FRAME, MIXED))
    gpus = (int(camera[1]) if camera else int(frame[1]) if frame
            else int(mixed[1]) * int(mixed[2]))
    steps = mg.equivalent_steps(earlier["single_gpu_curve"], quality[mg.METRICS[0]])
    a = mg.interpolate_time(times, steps)
    b = None
    train_baseline = a
    if camera:
        b = next((c["frame_s"] for c in multiview if c["cameras"] == gpus), None)
        train_baseline = min(a, b) if a is not None and b is not None else None
    per_run = [cm.test_matches(earlier["single_gpu_curve"], times, multiview,
                               quality[mg.METRICS[1]], r["frame_s"], r["raw_s"]) for r in found]
    test = {}
    for eps in per_run[0]:
        test[eps] = {"baseline": per_run[0][eps]["baseline"],
                     **{kind: spread(m[eps][f"speedup_{kind}"] for m in per_run)
                        for kind in ("calibrated", "raw")}}
    extra = {}
    if frame and found[0].get("median_s") is not None:
        # The frame interval drops the first and last <workers> completions of the run.
        median_s = mean(r["median_s"] for r in found)
        extra = {
            "handoff_ms": {k: mean(r["handoff_ms"][k] for r in found) for k in ("send", "recv")},
            "interval_count": found[0]["interval_count"], "median_raw_s": mean(
                r["raw_median_s"] for r in found),
            "median_speedup": mg.speedup(
                (test["0.03"]["baseline"] or {}).get("frame_s"), median_s),
        }
    return {
        **extra,
        "scene": scene, "name": name, "gpus": gpus,
        "split": "Camera" if camera else "Frame" if frame
                 else rf"Mix ${mixed[1]}\times{mixed[2]}$",
        "runs": found, "warmup_runs": warmups, "quality": quality,
        "warmup_raw_s": spread(r["raw_s"] for r in warmups),
        "frame_s": spread(r["frame_s"] for r in found),
        "raw_s": spread(r["raw_s"] for r in found),
        "test": test,
        "train": {"calibrated": spread(mg.speedup(train_baseline, r["frame_s"]) for r in found),
                  "raw": spread(mg.speedup(train_baseline, r["raw_s"]) for r in found),
                  "fixed_work": a is not None and b is not None and b <= a},
    }


def fixed_work(data, reference, found, gpus):
    """P-GPU camera split against one GPU running the same P views per step for the same steps."""
    one = measured(data, f"E-p1-v{gpus}", reference, single_gpu=True)
    if not one or not found:
        return None
    seconds = mean(r["frame_s"] for r in one)
    return {"one_gpu_s": seconds, "paths": [r["path"] for r in (*one, *found)],
            "speedup": spread(seconds / r["frame_s"] for r in found),
            "efficiency": spread(seconds / r["frame_s"] / gpus for r in found)}


def analyse(inputs, mgpu, g0, summary):
    """Every timed multi-GPU setting of the repeated runs, matched to single-GPU baselines."""
    rows, baselines, fixed, checks = [], {}, {}, []
    for scene, data in load_runs(inputs, mgpu).items():
        earlier = summary.get("scenes", {}).get(scene)
        every = [c for values in data["calibrations"].values() for c in values]
        if scene not in SCENES or earlier is None:
            continue
        checks += hardware_check(inputs, data, g0, scene)
        if not every:
            inputs.missing.add(f"{scene}: one-GPU calibration of the repeated runs")
            continue
        reference = median(c["ms_per_step"] for c in every)
        times, multiview = single_gpu_baselines(data, earlier, reference)
        if times is None:
            absent = [n for n in TIME_CURVE if not measured(data, n, reference, single_gpu=True)]
            inputs.missing.add(f"{scene}: {SINGLE_GPU}{scene} runs of {', '.join(absent)}")
            continue
        for gpus in FIXED_WORK_GPUS:
            found = [r for r in measured(data, f"T-p{gpus}", reference) if not r["warmup"]]
            value = fixed_work(data, reference, found, gpus)
            if value:
                fixed.setdefault(scene, {})[str(gpus)] = value
        baselines[scene] = {"reference_ms_per_step": reference, "time_curve": times,
                            "multiview": multiview}
        for name in sorted(data["jobs"]):
            camera, frame, mixed = (p.fullmatch(name) for p in (CAMERA, FRAME, MIXED))
            if not (camera or frame or mixed) or name == "T-p1":
                continue
            everything = measured(data, name, reference)
            found = [r for r in everything if not r["warmup"]]
            if not found:
                continue
            if mixed:
                config = data["jobs"][name][0]["result"]["config"]
                quality = mixed_quality(inputs, data, g0, scene, int(mixed[1]), int(mixed[2]),
                                        config["N"], config["L"])
            else:
                job = f"C-w{frame[1]}-L{frame[2]}" if frame else name
                quality = earlier_quality(earlier, job)
            if quality is None:
                inputs.missing.add(f"{scene}: quality of {name}")
                continue
            rows.append(analyse_row(scene, name, found, [r for r in everything if r["warmup"]],
                                    quality, earlier, times, multiview))
    return {"rows": rows, "baselines": baselines, "fixed_work": fixed, "hardware_check": checks,
            "step_time": step_times(inputs, mgpu)}


def step_times(inputs, mgpu):
    """Raw time per step of the repeated camera-split runs, warm-ups excluded."""
    result = {}
    for scene, data in load_runs(inputs, mgpu).items():
        for gpus in FIXED_WORK_GPUS:
            items = [i for i in data["jobs"].get(f"T-p{gpus}", []) if not i["warmup"]
                     and i["result"].get("timing", {}).get("ms_per_step")]
            if items:
                result.setdefault(scene, {})[str(gpus)] = {
                    **spread(i["result"]["timing"]["ms_per_step"] for i in items),
                    "paths": [display_path(i["path"]) for i in items]}
    return result


def profile_rows(inputs, mgpu):
    """Per-rank step decomposition of the profile runs, averaged over non-warm-up repetitions.

    dp.py --profile times the collective as one segment that holds both the wait for slower ranks
    and the transfer. Per run, the shortest collective over ranks is taken as the transfer (the
    last rank to arrive waits least) and each rank's excess over it as its wait; both are estimates.
    Computation is the sum of the other segments.
    """
    rows = []
    for scene, data in load_runs(inputs, mgpu).items():
        for name, items in sorted(data["jobs"].items(), key=lambda kv: kv[0].endswith("nopf")):
            match = PROFILE.fullmatch(name)
            if not match:
                continue
            runs, warmups = [], []
            for item in sorted(items, key=lambda i: i["repeat"]):
                timing = item["result"].get("timing", {})
                ranks = timing.get("segments_ms", {}).get("per_rank", [])
                if len(ranks) != int(match[1]) or not all(k in r for r in ranks for k in mg.SEGMENTS):
                    inputs.missing.add(f"{display_path(item['path'])} (profile segments)")
                    continue
                (warmups if item["warmup"] else runs).append((item, timing, ranks))
            if not runs:
                continue
            per_rank = []
            for rank in range(int(match[1])):
                values = []
                for _, _, ranks in runs:
                    transfer = min(r["allreduce"] for r in ranks)
                    values.append({
                        "compute_ms": sum(ranks[rank][k] for k in mg.SEGMENTS if k != "allreduce"),
                        "transfer_ms": transfer,
                        "wait_ms": ranks[rank]["allreduce"] - transfer,
                        **{f"{k}_ms": ranks[rank][k] for k in mg.SEGMENTS}})
                per_rank.append({"rank": rank, **{k: mean(v[k] for v in values) for k in values[0]}})
            loads = [t.get("load_s") for _, t, _ in runs]
            rows.append({
                "scene": scene, "gpus": int(match[1]), "prefetch": match[2] == "pf", "n": len(runs),
                "paths": [display_path(i["path"]) for i, _, _ in runs],
                "warmup_paths": [display_path(i["path"]) for i, _, _ in warmups],
                "ms_per_step": mean(t["ms_per_step"] for _, t, _ in runs),
                "load_s": None if any(v is None for v in loads) else mean(loads),
                "ranks": per_rank})
    return rows
