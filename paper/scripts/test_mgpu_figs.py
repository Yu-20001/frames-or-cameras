import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import mgpu_figs as m
from make_all import Inputs

CURVE = [{"steps": 100, "train_psnr": 30.0}, {"steps": 400, "train_psnr": 34.0}]


def test_interpolation_in_log_steps():
    assert math.isclose(m.equivalent_steps(CURVE, 32.0), 200.0)
    assert m.equivalent_steps(CURVE, 30.0) == 100
    assert m.equivalent_steps(CURVE, 34.0) == 400


def test_out_of_range_is_none_not_extrapolated():
    assert m.equivalent_steps(CURVE, 34.5) is None
    assert m.equivalent_steps(CURVE, 29.0) is None
    assert m.equivalent_steps([], 30.0) is None
    assert m.equivalent_steps(CURVE, None) is None


def test_calibration_conversion():
    assert m.normalize_time(10.0, 20.0, 25.0) == 12.5
    assert m.normalize_time(10.0, None, 25.0) is None
    assert m.normalize_time(None, 20.0, 25.0) is None


def test_stats_ignores_missing():
    assert m.stats([None, None]) is None
    assert m.stats([1.0, None, 3.0]) == {"mean": 2.0, "min": 1.0, "max": 3.0, "n": 2}


def test_frames_mean_skips_frame_zero():
    result = {"per_frame": [{"frame": 0, "x": 100}, {"frame": 1, "x": 2}, {"frame": 2, "x": 4}]}
    assert m.frames_mean(result, "x") == 3
    assert m.frames_mean(result, "missing") is None


def test_missing_and_incomplete_files(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({"complete": False}))
    inputs = Inputs()
    assert m.complete(inputs, tmp_path / "bad.json") == {}
    assert m.complete(inputs, tmp_path / "none.json") == {}
    assert len(inputs.missing) == 2


def test_generate_with_no_results(tmp_path):
    manifest = m.generate(tmp_path, tmp_path / "mgpu", tmp_path / "g0")
    summary = json.loads((tmp_path / "figures/mgpu_summary.json").read_text())
    assert summary["scenes"] == {}
    assert summary["missing"]
    assert not (tmp_path / "figures/fig_mgpu_speedup.pdf").exists()
    assert "tables/tab_mgpu_speedup.tex" in manifest


def test_time_interpolation_piecewise_linear_no_extrapolation():
    pts = [{"steps": 100, "frame_s": 2.0}, {"steps": 300, "frame_s": 6.0}]
    assert math.isclose(m.interpolate_time(pts, 200), 4.0)
    assert m.interpolate_time(pts, 100) == 2.0
    assert m.interpolate_time(pts, 50) is None
    assert m.interpolate_time(pts, 301) is None
    assert m.interpolate_time([], 100) is None


def test_time_curve_takes_faster_source():
    def entry(job, steps, frame, gpus=1):
        return {"job": job, "steps": steps, "gpus": gpus,
                "measurements": [{"frame_s": frame, "raw_frame_s": frame, "path": job}]}
    entries = [entry("C-seq-n500", 500, 10.0), entry("D-p1-n500", 500, 11.0),
               entry("B-p2", 62, 1.0, gpus=2), entry("B-p1", 62, 1.4)]
    points = m.time_curve(entries)
    assert [(p["steps"], p["frame_s"]) for p in points] == [(62, 1.4), (500, 10.0)]


def test_real_sequential_self_speedup_near_one():
    root = Path(__file__).resolve().parents[2] / "experiments"
    mgpu, g0 = root / "mgpu/results", root / "g0/results"
    if not list(mgpu.glob("modal_*/*/basketball/seq_*.json")):
        return
    summary = m.summarize(Inputs(), mgpu, g0)
    rows = [e for e in summary["scenes"]["basketball"]["settings"] if e["job"].startswith("C-seq-n")]
    assert rows
    for entry in rows:
        value = entry["stats"]["speedup"]
        assert value is not None and 0.97 <= value["mean"] <= 1.03, entry["job"]


def camera_summary(tmp_path, *, missing=None, biased=False, ranks=2):
    mgpu, g0 = tmp_path / "mgpu", tmp_path / "g0"
    bench = mgpu / "modal_test" / "bench"
    timed = bench.with_name("timed")
    scene = "basketball"
    quality = {"train_psnr": 34.0, "test_psnr_cc": 29.0}

    def write(path, **data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"complete": True, "frames_done": 2, **data}))

    def dp(run, job, *, count=1, views=1, steps=62, seconds=1.24, config=None,
           timing=None, metrics=quality, video=scene):
        write(run / video / f"dp_b{count * views}N{steps}_{job}.json",
              config={"ranks": count, "reg": "shard", "compile": True, "adam": "none",
                      **(config or {})},
              per_frame=[{"frame": 1, "seconds": seconds, **metrics}], timing=timing or {})

    for run, step_ms in ((bench, 20), (timed, 25)):
        dp(run / "calibration", "calib-p1", timing={"ms_per_step": step_ms})
    for steps, train in ((62, 30.0), (125, quality["train_psnr"])):
        write(g0 / scene / f"seqn{steps}_50_cc.json",
              per_frame=[{"frame": 1, **quality, "train_psnr": train}])
    dp(bench, "D-p1-n62")
    if missing != "a":
        dp(bench, "D-p1-n125", steps=125, seconds=2.5)
    if missing != "b" and ranks > 1:
        dp(bench, "E-p1-v2", views=2, seconds=2.0)
    if missing != "B":
        dp(bench, f"B-p{ranks}", count=ranks, steps=125 if missing == "N" else 62,
           config={"adam": "g"} if missing == "adam" else None,
           video="juggle" if missing == "scene" else scene)
    dp(timed, f"T-p{ranks}", count=ranks, config={"eval": "skip"}, metrics={},
       timing={"frame_interval_s": 1.5, "frame_interval_median_s": 1.0,
               "interval_biased": biased})
    summary = m.summarize(Inputs(), mgpu, g0)
    return next(e["measurements"][0] for e in summary["scenes"][scene]["settings"]
                if e["job"] == f"T-p{ranks}")


@pytest.mark.parametrize("missing", ["B", "N", "adam", "scene"])
def test_t_requires_matching_b_quality(tmp_path, missing):
    row = camera_summary(tmp_path, missing=missing)
    assert row["baseline_b_s"] is not None
    assert row["quality_sources"] == {}
    assert row["equivalent_steps"] is None
    assert row["speedup"] is None
    assert row["speedup_mean_uncalibrated"] is None


@pytest.mark.parametrize("missing", ["a", "b"])
def test_t_requires_both_applicable_baselines(tmp_path, missing):
    row = camera_summary(tmp_path, missing=missing)
    assert row[f"baseline_{missing}_s"] is None
    other = "b" if missing == "a" else "a"
    assert row[f"baseline_{other}_s"] is not None
    assert row["equivalent_steps"] == 125
    assert row["speedup"] is None
    assert row["speedup_mean_calibrated"] is None
    assert row["speedup_mean_uncalibrated"] is None


def test_t_rejects_biased_interval(tmp_path):
    row = camera_summary(tmp_path, biased=True)
    assert row["baseline_a_s"] is not None
    assert row["baseline_b_s"] is not None
    assert row["raw_frame_s"] is None
    assert row["frame_s"] is None
    assert row["speedup"] is None
    assert row["speedup_mean_uncalibrated"] is None


def test_t_single_gpu_uses_baseline_a(tmp_path):
    row = camera_summary(tmp_path, ranks=1)
    assert row["baseline_b_s"] is None
    assert row["raw_frame_s"] == 1.5
    assert row["speedup_mean_uncalibrated"] == pytest.approx(2.5 * 22.5 / 20 / 1.5)
    assert row["speedup"] == pytest.approx(2.5 / 20 * 25 / 1.5)


def test_recorded_camera_and_handoff_speedups():
    root = Path(__file__).resolve().parents[2] / "experiments"
    summary = m.summarize(Inputs(), root / "mgpu/results", root / "g0/results")
    entries = {entry["job"]: entry for entry in summary["scenes"]["basketball"]["settings"]}
    for ranks, raw, calibrated in ((2, "1.63", "1.62"), (4, "3.00", "3.01"), (8, "4.35", "4.66")):
        t = entries[f"T-p{ranks}"]["measurements"][0]
        b = entries[f"B-p{ranks}"]["measurements"][0]
        assert f"{t['speedup_mean_uncalibrated']:.2f}" == raw
        assert f"{t['speedup_mean_calibrated']:.2f}" == calibrated
        assert t["equivalent_steps"] == b["equivalent_steps"]
        for metric in m.METRICS:
            assert t[metric] == b[metric]
            assert t["quality_sources"][metric] == {"kind": "borrowed", "path": b["path"]}

    c = entries["C-w8-L62"]["measurements"][0]
    assert f"{c['speedup_mean_uncalibrated']:.2f}" == "2.53"
    assert f"{c['speedup_mean_calibrated']:.2f}" == "2.67"
    assert f"{c['speedup_median_calibrated']:.2f}" == "2.73"
    assert c["speedup"] == c["speedup_median_calibrated"]
