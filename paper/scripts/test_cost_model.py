"""Check M1's baseline selection, provenance and held-out split."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import cost_model as model
import mgpu_figs as mg
from make_all import Inputs, ROOT


def curve(*pairs):
    return [{"steps": steps, model.TEST: db, "path": f"q-{steps}"} for steps, db in pairs]


def times(*pairs):
    return [{"steps": steps, "frame_s": sec, "path": f"t-{steps}"} for steps, sec in pairs]


def test_baseline_accepts_early_crossing_before_quality_drops():
    points = curve((100, 28), (400, 30), (800, 28))
    timing = times((100, 1), (400, 4), (800, 8))
    baseline = model.test_baseline(points, timing, [], 29)
    assert baseline["steps"] == pytest.approx(200)
    assert baseline["frame_s"] == pytest.approx(2)
    assert baseline["quality_paths"] == ["q-100", "q-400"]


def test_baseline_checks_time_knots_and_clips_to_measured_range():
    points = curve((100, 28), (400, 30), (800, 28))
    timing = times((250, 4), (300, 1), (350, 2))
    baseline = model.test_baseline(points, timing, [], 29)
    assert baseline["steps"] == 300
    assert baseline["timing_paths"] == ["t-300"]
    assert model.test_baseline(points, times((100, 1), (150, 1.5)), [], 29) is None
    assert model.test_baseline(points, timing, [], 30.1) is None


def test_qualified_single_gpu_multiview_competes_without_a_time_curve():
    points = curve((100, 28), (400, 30))
    timing = times((100, 1), (400, 4))
    multiview = {"kind": "E-p1-v2", "frame_s": 1.5, model.TEST: 29}
    assert model.test_baseline(points, [], [multiview], 29) is multiview
    assert model.test_baseline(points, timing, [multiview], 29) is multiview
    assert model.test_baseline(points, timing, [multiview], 29.1)["kind"] == "sequential"


@pytest.fixture(scope="module")
def results():
    g0 = ROOT / "experiments/g0/results"
    summary = mg.summarize(Inputs(), ROOT / "experiments/mgpu/results", g0)
    scenes = {scene: summary["scenes"][scene] for scene in model.SCENES}
    return scenes, g0


def test_measured_speedups_reuse_f11_and_matching_50_frame_b_quality(results):
    scenes, g0 = results
    speedups = model.measured_speedups(Inputs(), scenes, g0)
    for scene, data in scenes.items():
        by_path = {row["path"]: row for entry in data["settings"] for row in entry["measurements"]}
        for row in (row for row in speedups["rows"] if row["scene"] == scene):
            source = by_path[row["path"]]
            for name, value in row["train_f11"].items():
                assert value == source[name]
            assert row["frame_mean_s_raw"] == source["raw_frame_mean_s"]
            matched = [item["baseline"]["frame_s"] for item in row["test"].values() if item["baseline"]]
            assert matched == sorted(matched, reverse=True)
        for e in speedups["baselines"][scene]["multiview"]:
            b_path, = e["quality_paths"]
            assert b_path.endswith(f"_50_B-p{e['cameras']}.json")
            assert e[model.TEST] == by_path[b_path][model.TEST]


def test_holdout_values_do_not_change_model_predictions(results):
    scenes, g0 = results
    speedups = model.measured_speedups(Inputs(), scenes, g0)
    nominal = model.build_model(Inputs(), scenes, g0, speedups)
    assert nominal["held_out_validation"]["interval"]["n"] > 0
    altered = {
        scene: {**data, "reference_calibration_ms_per_step": 100,
                "settings": [
                    {**entry, "measurements": [
                        {**row, "raw_frame_mean_s": 123, "raw_ms_per_step": 100, model.TEST: 40,
                         model.TRAIN: 40} if entry["gpus"] >= 4 else row
                        for row in entry["measurements"]
                    ]}
                    for entry in data["settings"]
                ]}
        for scene, data in scenes.items()
    }
    retest = model.build_model(Inputs(), altered, g0, speedups)
    assert nominal["two_gpu_profile"] == retest["two_gpu_profile"]
    assert nominal["held_out_validation"] != retest["held_out_validation"]
    for scene in scenes:
        expected, modified = nominal["scenes"][scene], retest["scenes"][scene]
        assert expected["parameters"] == modified["parameters"]
        assert expected["single_gpu_time_curve"] == modified["single_gpu_time_curve"]
        assert [{k: v for k, v in row.items() if k != "actual"} for row in expected["rows"]] == [
            {k: v for k, v in row.items() if k != "actual"} for row in modified["rows"]
        ]
        assert expected["sensitivity"] == modified["sensitivity"]
    fit_paths = nominal["fit_and_prediction_sources"]["inputs"]
    assert all("/bench4-" not in path and "/bench8-" not in path for path in fit_paths)
