"""Checks that the per-frame contrast numbers follow from the saved results."""

import json

import paper_tables
from make_all import ROOT, Inputs


G0 = ROOT / "experiments/g0/results"
TAOGS = ROOT / "experiments/taogs/results"
SUMMARY = ROOT / "paper/figures/mgpu_summary.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contrast():
    return paper_tables.per_frame_contrast(Inputs(), G0, TAOGS, load(SUMMARY))


def test_regularizer_shares_come_from_the_profiles():
    shares = contrast()["regularizer_share"]
    profile = load(G0 / "basketball/profile_step.json")
    parts = profile["segmented_ms"]
    assert shares["dynamic3dgs_basketball"]["share"] == (
        parts["regularisers"] + parts["backward_regularisers"]) / profile["segmented_total_ms"]
    motion = load(TAOGS / "profile_step_motion.json")
    assert shares["taogs_motion"]["share"] == 1 - motion["noreg_ms_per_step"] / motion["plain_ms_per_step"]


def test_per_frame_costs_use_the_named_runs():
    costs = contrast()["per_frame_costs"]["basketball"]
    for job, row in costs.items():
        timing = load(ROOT / row["path"])["timing"]
        assert row["path"].endswith(f"_{job}.json")
        assert row["load_s"] == timing["load_s"]
        assert row["step_time_s"] == row["steps"] * timing["ms_per_step"] / 1000
        assert row["load_share_at_static_steps"] == row["load_s"] / (
            30_000 * timing["ms_per_step"] / 1000)
    assert costs["C-w8-L62"]["handoff_ms"]["send"] > 0


def test_missing_inputs_leave_the_sections_empty(tmp_path):
    result = paper_tables.per_frame_contrast(Inputs(), tmp_path, tmp_path, {})
    assert result == {"regularizer_share": {}, "per_frame_costs": {}, "camera_steps": {}}


HIGH_MOTION = ROOT / "experiments/taogs/results_160"


def test_taogs_split_means_match_the_saved_evaluations():
    rows = paper_tables.taogs_splits(Inputs(), HIGH_MOTION)
    seen = 0
    for row in rows:
        for split in paper_tables.TAOGS_SPLITS:
            for views in paper_tables.TAOGS_VIEWS:
                if split not in row or row[split][views] is None:
                    continue
                saved = load(HIGH_MOTION / f"{row[split]['run']}_{views}.json")
                assert saved["frames"] == [0, 30]
                assert abs(row[split][views] - saved["mean_after_first"]["psnr_fg"]) < 1e-9
                seen += 1
    assert seen == 18


def test_taogs_splits_compare_equal_critical_paths():
    for row in paper_tables.taogs_splits(Inputs(), HIGH_MOTION):
        steps = row["critical_path_steps"]
        if "frame" in row:
            assert row["frame"]["run"] == f"wfN10000L{steps}"
        if "camera" in row:
            assert row["camera"]["run"] == f"camB{row['split_gpus']}N{steps}"
        if "sequential" in row and steps != 10_000:
            assert row["sequential"]["run"] == f"app{steps}"


def test_taogs_missing_evaluations_are_dashes(tmp_path):
    rows = paper_tables.taogs_splits(Inputs(), tmp_path)
    out = tmp_path / "table.tex"
    paper_tables.taogs_splits_table(out, rows)
    assert "10,000 & 1 & --- / --- & --- & --- " in out.read_text()


GSTREAM = ROOT / "experiments/gstream/results"


def test_gstream_means_match_the_saved_runs():
    quality = paper_tables.gstream_quality(Inputs(), GSTREAM)
    assert [r["run"] for r in quality["rows"]] == [run for _, _, run in paper_tables.GSTREAM_RUNS]
    original = load(GSTREAM / "orig.json")["mean_psnr_trained"]
    for row in quality["rows"]:
        saved = load(GSTREAM / f"{row['run']}.json")
        assert abs(row["psnr"]["all"] - saved["mean_psnr_trained"]) < 1e-9
        assert abs(row["delta"]["all"] - (saved["mean_psnr_trained"] - original)) < 1e-9
        assert abs(row["train_s"] - saved["mean_train_s"]) < 1e-9
        halves = (24 * row["psnr"]["first"] + 25 * row["psnr"]["second"]) / 49
        assert abs(halves - row["psnr"]["all"]) < 1e-9
    unmodified = quality["unmodified"]
    saved = load(GSTREAM / "baseline_50.json")
    assert abs(unmodified["psnr"]["all"] - saved["mean_psnr_trained"]) < 1e-9
    assert unmodified["train_s"] is None


def test_gstream_splits_compare_equal_critical_paths():
    rows = paper_tables.gstream_quality(Inputs(), GSTREAM)["rows"]
    for row in rows:
        if row["setting"] == "Frame split":
            assert row["steps_per_frame"] == 250 and row["views_per_step"] == 1
            assert row["critical_path_steps"] == 250 // row["split_gpus"]
        else:
            assert row["critical_path_steps"] == row["steps_per_frame"]
        if row["setting"] == "Camera split":
            assert row["views_per_step"] == row["split_gpus"]
        if row["setting"].startswith("Sequential"):
            assert row["views_per_step"] == 1
    # No sequential run exists at the eight-GPU path length.
    assert not any(r["setting"] == "Sequential" and r["critical_path_steps"] < 63 for r in rows)


def test_step_shares_follow_the_profiles():
    shares = paper_tables.step_shares(Inputs(), G0, TAOGS, GSTREAM)
    by_case = {(r["pipeline"], r["case"]): r for r in shares}
    parts = load(G0 / "juggle/profile_step.json")
    segmented = parts["segmented_ms"]
    juggle = by_case["Dynamic 3D Gaussians", "Juggle"]
    assert abs(juggle["all"] - juggle["loss"]
               - segmented["adam"] / parts["segmented_total_ms"]) < 1e-12
    profile = load(GSTREAM / "profile_step.json")
    stages = (profile["stage1"], profile["stage2"])
    weighted = (sum(s["steps"] * s["camera_independent_ms"] for s in stages)
                / sum(s["steps"] * s["segmented_total_ms"] for s in stages))
    row = by_case["3DGStream", "Frame, step-weighted"]
    assert abs(row["all"] - weighted) < 1e-12 and row["loss"] == 0
    assert by_case["TaoGS", "Appearance stage"]["all"] is None


def test_gstream_missing_runs_are_left_out(tmp_path):
    quality = paper_tables.gstream_quality(Inputs(), tmp_path)
    assert quality == {"rows": [], "unmodified": None}
    assert paper_tables.step_shares(Inputs(), tmp_path, tmp_path, tmp_path) == []
