"""Sampling windows of the frame-split interval, from the events of each timed run.

mgpu/handoff.py reports the frame interval of a pipeline run over its *central* window: the
completions of the first and last ``workers`` frames are dropped, and the mean gap between the
remaining adjacent completions is taken. This module recomputes that window from the saved
``*.events.jsonl`` (``frame_end`` events) and compares it with the mean over *all* adjacent
completions, which also covers the ramp-up and drain of the pipeline, and with the *median* of all
adjacent gaps of each run, which a few long pauses of one worker cannot move.
"""

import json
from pathlib import Path
from statistics import median, stdev

# A handoff whose host-side send takes at least this long (a run's median is about 0.1 s) is a stall.
STALL_CPU_MS = 1000
# A gap between adjacent completions above this is a pause of the pipeline, not a slow frame.
PAUSE_S = 5.0


def completion_times(events_path):
    """Sorted times of the ``frame_end`` events of one run."""
    events = (json.loads(line) for line in Path(events_path).read_text().splitlines() if line)
    return sorted(e["time"] for e in events if e["ev"] == "frame_end")


def gaps(times):
    """Gaps between adjacent completions."""
    return [b - a for a, b in zip(times, times[1:])]


def central(times, workers):
    """Adjacent gaps among the completions left after dropping ``workers`` at each end."""
    return gaps(times[workers:len(times) - workers])


def mean(values):
    return sum(values) / len(values) if values else None


def sd(values):
    """Sample standard deviation; None for fewer than two runs."""
    return stdev(values) if len(values) > 1 else None


def median_gap(times):
    """Median over every adjacent gap of one run (None for fewer than two completions).

    The median of the gaps of one run, not of the pooled gaps of several runs: each run is
    summarised first, then the runs of a setting are averaged.
    """
    every = gaps(times)
    return median(every) if every else None


def run_windows(events_path, workers):
    """Mean adjacent gap and number of gaps, over the central window and over all completions,
    and the median over all adjacent gaps."""
    times = completion_times(events_path)
    inner, every = central(times, workers), gaps(times)
    return {"central_s": mean(inner), "central_n": len(inner),
            "all_s": mean(every), "all_n": len(every), "median_s": median_gap(times)}


def events_path(result_path):
    return Path(result_path).with_suffix(".events.jsonl")


def frame_windows(root, runs, workers):
    """Windows of the runs of one frame-split row, calibrated like the row's ``frame_s``.

    Each run's gaps are scaled by its own calibration factor (its calibrated over raw interval),
    so ``central_s`` reproduces the row's calibrated mean. Every window is first computed within
    each run; a setting with several runs takes the mean over runs (``central_s`` ...) and the
    sample standard deviation over runs (``central_sd`` ..., None for one run). Returns None when
    an events file is missing.
    """
    found = []
    for run in runs:
        path = events_path(Path(root) / run["path"])
        if not path.is_file():
            return None
        window = run_windows(path, workers)
        scale = run["frame_s"] / run["raw_s"]
        found.append({"path": run["path"], "scale": scale, **window,
                      "central_cal_s": window["central_s"] * scale,
                      "all_cal_s": window["all_s"] * scale,
                      "median_cal_s": window["median_s"] * scale})
    return {"runs": found,
            "central_s": mean([f["central_cal_s"] for f in found]),
            "all_s": mean([f["all_cal_s"] for f in found]),
            "median_s": mean([f["median_cal_s"] for f in found]),
            "central_sd": sd([f["central_cal_s"] for f in found]),
            "all_sd": sd([f["all_cal_s"] for f in found]),
            "median_sd": sd([f["median_cal_s"] for f in found]),
            "runs_n": len(found),
            "central_n": sorted({f["central_n"] for f in found}),
            "all_n": sorted({f["all_n"] for f in found})}


def camera_median(result, run):
    """Calibrated median adjacent gap of one camera-split run, from its saved result.

    Camera runs save no events; dp.py stores ``timing.frame_interval_median_s``, the (upper)
    median over every gap between trained frames, the same set of gaps as its mean. The run's own
    calibration factor is applied like for its mean.
    """
    median_s = result.get("timing", {}).get("frame_interval_median_s")
    return None if median_s is None else median_s * run["frame_s"] / run["raw_s"]


def window_ratios(frame, camera_s, camera_median_s=None):
    """Frame over camera interval under the central, the all-gap and the median window.

    ``camera_s`` is the camera split's calibrated mean, unchanged; camera runs keep the window of
    the main analysis. The median ratio divides the frame split's mean over runs of the per-run
    median gap by the camera split's mean over runs of its per-run median gap.
    """
    found = {"central": frame["central_s"] / camera_s, "all": frame["all_s"] / camera_s}
    if camera_median_s is not None and frame.get("median_s") is not None:
        found["median"] = frame["median_s"] / camera_median_s
    return found


def window_ratio_spreads(frame, camera_s, camera_median_s=None):
    """Sample standard deviation over the frame-split runs of each window's ratio to the camera
    split (the camera interval is the mean over its runs, so only the frame side varies); None
    for one run. Same keys as ``window_ratios``."""
    runs = frame["runs"]
    found = {"central": sd([r["central_cal_s"] / camera_s for r in runs]),
             "all": sd([r["all_cal_s"] / camera_s for r in runs])}
    if camera_median_s is not None and all(r.get("median_cal_s") is not None for r in runs):
        found["median"] = sd([r["median_cal_s"] / camera_median_s for r in runs])
    return found


def handoff_medians(events_path):
    """Median ``send_ms`` of the ``handoff_sent`` events and median ``recv_ms`` of the
    ``handoff_recv`` events of one run (None where a run has none)."""
    events = [json.loads(line) for line in Path(events_path).read_text().splitlines() if line]
    sent = [e["send_ms"] for e in events if e["ev"] == "handoff_sent" and "send_ms" in e]
    received = [e["recv_ms"] for e in events if e["ev"] == "handoff_recv" and "recv_ms" in e]
    return {"send_ms": median(sent) if sent else None,
            "recv_ms": median(received) if received else None,
            "handoffs": len(sent)}


def stalls(events_path, threshold_ms=STALL_CPU_MS):
    """Host-side stalls of one frame-split run, from its events.

    A stall is a ``handoff_sent`` whose ``cpu_ms`` is at least ``threshold_ms``. For each one the
    frame, the worker and ``cpu_ms`` are kept, with the sending frame's ``train_ms`` over the
    run's median ``train_ms`` (None if that frame has no ``frame_end``). Also the pauses: adjacent
    completion gaps above ``PAUSE_S``.
    """
    events = [json.loads(line) for line in Path(events_path).read_text().splitlines() if line]
    ends = [e for e in events if e["ev"] == "frame_end"]
    train = {(e["frame"], e["worker"]): e["train_ms"] for e in ends}
    typical = median(train.values()) if train else None
    sent = [e for e in events if e["ev"] == "handoff_sent"]
    found = [{"frame": e["frame"], "worker": e["worker"], "cpu_ms": e["cpu_ms"],
              "train_ratio": (train[e["frame"], e["worker"]] / typical
                              if (e["frame"], e["worker"]) in train else None)}
             for e in sorted(sent, key=lambda e: e["frame"]) if e["cpu_ms"] >= threshold_ms]
    every = gaps(sorted(e["time"] for e in ends))
    pauses = [g for g in every if g > PAUSE_S]
    return {"stalls": found, "median_cpu_ms": median(e["cpu_ms"] for e in sent) if sent else None,
            "pauses_s": pauses, "other_max_s": max((g for g in every if g <= PAUSE_S), default=None),
            "median_gap_s": median(every) if every else None, "mean_gap_s": mean(every),
            "max_gap_s": max(every, default=None),
            "max_cpu_ms": max((e["cpu_ms"] for e in sent), default=None), "gaps": len(every)}
