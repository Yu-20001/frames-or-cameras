"""Rules of the fixed-target comparison, on made-up runs, and its independence from the old rows."""

import json
import re

import p0
import target_outputs
import target_text
import targets
from make_all import ROOT, Inputs


MGPU = ROOT / "experiments/mgpu/results"
G0 = ROOT / "experiments/g0/results"
CARD = "NVIDIA A100-SXM4-80GB"
DIRECT_MACROS = ("DirectBbFour", "DirectBbEight", "DirectJgFour", "DirectJgEight", "DirectRange",
                 "AbstractDirect", "DirectSentence", "DirectByGpus")
# Made-up emulation quality, (test, train). Target A of this reference needs test >= 29.97 and
# train >= 34.97; sequential training reaches that train bound between 1000 and 2000 steps.
EMULATED = {
    "seq": (30.00, 35.00), "seqn62": (29.50, 33.00), "seqn125": (29.90, 33.80),
    "seqn250": (30.01, 34.30), "seqn500": (30.02, 34.60), "seqn1000": (29.99, 34.90),
    "b4N62": (30.020, 34.20), "b8N62": (30.025, 34.40), "b8N250": (30.05, 35.10),
    "b8N31": (29.969, 33.90), "wfcN500L125": (30.01, 34.50), "wfcN500L62": (30.00, 34.40),
    "wfcN124L62b2": (29.99, 34.30),
}


def emulation_root(root):
    folder = root / "g0/basketball"
    folder.mkdir(parents=True)
    for schedule, (test, train) in EMULATED.items():
        rows = [{"frame": f, "test_psnr_cc": test, "train_psnr": train} for f in range(50)]
        (folder / f"{schedule}_50_cc.json").write_text(
            json.dumps({"complete": True, "per_frame": rows}))
    return root / "g0"


class Run:
    """One made-up launch directory with its calibration load and job order."""

    def __init__(self, mgpu, campaign, name, ms=20.0):
        self.path = mgpu / campaign / name
        self.folder = self.path / "basketball"
        self.folder.mkdir(parents=True)
        self.order = []
        self.save("dp_b1N100_shard_c_6_L-head", 6, {"ms_per_step": ms}, ranks=1)

    def save(self, stem, frames, timing, ranks=None, seconds=None):
        config = {"gpu_names": [CARD]}
        if stem.startswith("dp_"):
            config["ranks"] = ranks
        elif stem.startswith("ho_"):
            config["workers"] = int(re.search(r"_w(\d+)_", stem)[1])
        result = {"complete": True, "seq": "basketball", "frames_done": frames, "config": config,
                  "timing": timing, "per_frame": [
                      {"frame": f, "seconds": seconds} for f in range(frames)]}
        (self.folder / f"{stem}.json").write_text(json.dumps(result))
        self.order.append(stem.rsplit("_", 1)[1])
        rows = [{"id": i, "rc": 0, "seconds": 1.0, "skipped": False} for i in self.order]
        (self.path / "status.json").write_text(json.dumps(rows))

    def camera(self, gpus, steps, job, seconds, frames=20):
        self.save(f"dp_b{gpus}N{steps}_shard_c_{frames}_{job}", frames,
                  {"frame_interval_s": seconds, "interval_biased": False}, ranks=gpus)

    def frame(self, workers, steps, release, job, seconds, frames=20):
        self.save(f"ho_N{steps}L{release}_w{workers}_c_{frames}_{job}", frames,
                  {"frame_interval_s": seconds, "frame_interval_median_s": seconds})

    def sequential(self, steps, job, seconds, frames=20):
        self.save(f"seq_N{steps}_w1_c_{frames}_{job}", frames,
                  {"frame_interval_s": seconds, "frame_interval_median_s": seconds})

    def views(self, cameras, steps, job, seconds):
        self.save(f"dp_b{cameras}N{steps}_r1v{cameras}_shard_c_20_{job}", 20,
                  {"frame_interval_s": 99.0, "interval_biased": True}, ranks=1, seconds=seconds)


def repeated_runs(mgpu):
    """Multi-GPU repeated runs: two camera rows 0.005 dB apart, one row just short of target B."""
    run = Run(mgpu, "modal_20261129", "p0g8-basketball")
    run.camera(4, 62, "T-p4-r1", 9.0)  # first timed job of the launch: the warm-up
    for repeat in (2, 3):
        run.camera(4, 62, f"T-p4-r{repeat}", 1.0)
        run.camera(8, 62, f"T-p8-r{repeat}", 1.6)
        run.camera(8, 31, f"TB-p8-n31-r{repeat}", 0.5)
        run.frame(4, 500, 125, f"CT-w4-L125-r{repeat}", 2.5)
    return run


def one_gpu_runs(mgpu, longest=500):
    run = Run(mgpu, "modal_20261129", "p0g1-basketball")
    run.save("dp_b1N62_shard_c_50_D-p1-n62", 50, {}, ranks=1, seconds=1.4)
    for steps in (125, 250, 500):
        if steps <= longest:
            run.sequential(steps, f"C-seq-n{steps}", steps * 0.02)
    run.views(4, 62, "E-p1-v4", 4.0)
    return run


def long_target_runs(mgpu, ms=20.0):
    run = Run(mgpu, "modal_20261201_tgt", "p0g1-basketball", ms)
    run.sequential(2000, "S-seq-n2000", 40.0, frames=6)
    run.sequential(1000, "S-seq-n1000", 20.0, frames=8)
    return run


def analyse(tmp_path):
    g0 = emulation_root(tmp_path) if not (tmp_path / "g0").exists() else tmp_path / "g0"
    return targets.analyse(Inputs(), tmp_path / "mgpu", g0, {})


def macros(scenes):
    return target_text.macros(scenes, [])


def table_rows(tmp_path, scenes, target):
    out = tmp_path / "table.tex"
    target_outputs.main_table(out, scenes)
    block = out.read_text().split(f"Basketball, target {target}")[1].split(r"\midrule")[0]
    return {line.split(" & ")[0]: line.rstrip(" \\").split(" & ")
            for line in block.splitlines()[1:] if "&" in line}


def test_rows_close_in_quality_share_one_baseline(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    one_gpu_runs(tmp_path / "mgpu")
    data = analyse(tmp_path)["basketball"]["targets"]["B"]
    four, eight = data["rows"]["camera4"], data["rows"]["camera8"]
    assert abs(four["margins"]["test_psnr_cc"] - eight["margins"]["test_psnr_cc"] + 0.005) < 1e-9
    assert four["met"] and eight["met"]
    base = data["baseline"]["frame_s"]
    for row in (four, eight):
        assert abs(row["speedup"]["mean"] - base / row["frame_s"]["mean"]) < 1e-12
    assert abs(four["speedup"]["mean"] / eight["speedup"]["mean"]
               - eight["frame_s"]["mean"] / four["frame_s"]["mean"]) < 1e-12


def test_a_row_just_short_of_the_target_is_unmet_and_has_no_speedup(tmp_path):
    run = Run(tmp_path / "mgpu", "modal_20261129", "p0g8-basketball")
    run.camera(8, 31, "TB-p8-n31-r1", 0.5)
    run.camera(8, 31, "TB-p8-n31-r2", 0.5)
    one_gpu_runs(tmp_path / "mgpu")
    scenes = analyse(tmp_path)
    row = scenes["basketball"]["targets"]["B"]["rows"]["camera8"]
    # 29.969 against a bound of 29.97: it would pass if the value were rounded to two places.
    assert -0.0011 < row["margins"]["test_psnr_cc"] < 0 and not row["met"]
    assert row["speedup"] is None and row["speedup_original"] is None
    cells = table_rows(tmp_path, scenes, "B")["Camera, 8"]
    assert cells[-1] == r"\multicolumn{2}{c}{\emph{unmet}}" and "$-0.001$" in cells
    assert macros(scenes)["BbBCamEightSpeed"] == "--"


def test_the_fastest_qualifying_row_wins_even_when_a_faster_one_is_unmet(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    row = analyse(tmp_path)["basketball"]["targets"]["B"]["rows"]["camera8"]
    assert row["steps"] == 62 and row["met"] and row["frame_s"]["mean"] == 1.6


def test_the_first_timed_job_of_a_repeated_launch_is_left_out(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    row = analyse(tmp_path)["basketball"]["targets"]["B"]["rows"]["camera4"]
    assert row["frame_s"] == {"mean": 1.0, "sd": 0.0, "n": 2}


def test_a_target_campaign_drops_only_its_warm_up_jobs(tmp_path):
    run = Run(tmp_path / "mgpu", "modal_20261128_tgt", "p0g8-basketball")
    run.camera(8, 250, "W-TA-p8-n250-r1", 9.0, frames=4)
    for repeat in (1, 2, 3):
        run.camera(8, 250, f"TA-p8-n250-r{repeat}", 4.0, frames=16)
    row = analyse(tmp_path)["basketball"]["targets"]["A"]["rows"]["camera8"]
    assert row["met"] and row["frame_s"]["n"] == 3 and row["frame_s"]["mean"] == 4.0
    assert row["samples"] == 3 * 14


def test_no_baseline_prints_dashes_and_speed_sentences_without_numbers(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    scenes = analyse(tmp_path)
    assert all(t["baseline"] is None for t in scenes["basketball"]["targets"].values())
    for target in targets.TARGETS:
        rows = table_rows(tmp_path, scenes, target)
        assert set(rows["One GPU, fastest"][1:]) == {"--"}
        for cells in rows.values():
            assert cells[-1] in ("--", r"\multicolumn{2}{c}{\emph{unmet}}")
    found = macros(scenes)
    for name in ("AbstractA", "AbstractB"):
        assert found[name].endswith(".") and not re.search(r"\d|\\times", found[name]), name
    for name, value in found.items():
        # No ratio against one GPU or the original schedule appears; "4x62" configurations are not
        # ratios. The only exceptions are these named macros: a same-GPU-count ratio of the two
        # splits needs no baseline and is checked in the tests below.
        if name in DIRECT_MACROS:
            continue
        assert not re.search(r"\d\.\d\d\$\\times\$", value), (name, value)
        if name.endswith(("Speed", "Orig")):
            assert value == "--", name
    for name in ("AResult", "BResult"):
        assert "No speedup over one GPU" in found[name] and "speedups are" not in found[name]


def test_without_any_timing_run_no_sentence_holds_a_number(tmp_path):
    scenes = analyse(tmp_path)
    found = macros(scenes)
    assert set(found) == set(macros({}))
    for name, value in found.items():
        # The threshold and the reference qualities come from emulation, not from timing.
        if name not in ("Delta", "RefSentence") and not name.endswith(("Margin", "Config")):
            assert not re.search(r"\d", value), (name, value)
            assert value in ("", "--") or value.endswith("."), (name, value)
    target_outputs.main_table(tmp_path / "table.tex", scenes)
    target_outputs.efficiency_table(tmp_path / "eff.tex", scenes)
    target_outputs.figure(tmp_path / "figure.pdf", target_outputs.figure_data(scenes))
    assert (tmp_path / "figure.pdf").is_file()


def test_a_baseline_that_would_need_extrapolation_is_not_used(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    one_gpu_runs(tmp_path / "mgpu")
    scene = analyse(tmp_path)["basketball"]
    a, b = scene["targets"]["A"], scene["targets"]["B"]
    assert a["emulated_minimum_steps"] > 1000 and a["baseline"] is None
    assert a["rows"]["camera4"] is not None and scene["original"] is None
    one = b["baseline"]
    assert one["kind"] == "sequential" and one["timed_steps"] == [125, 250]
    # The smallest integer step count that meets the bound, and no smaller one.
    assert targets.qualifies(targets.quality_at(scene["sequential_curve"], one["steps"]),
                             scene["reference"], "B")
    assert not targets.qualifies(targets.quality_at(scene["sequential_curve"], one["steps"] - 1),
                                 scene["reference"], "B")
    assert abs(one["frame_s"] - one["steps"] * 0.02) < 1e-9
    # The four-view run qualifies too, but is slower.
    assert [c["kind"] for c in one["candidates"]] == ["sequential", "views"]


def test_target_baselines_make_speedups_appear(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    one_gpu_runs(tmp_path / "mgpu")
    run = Run(tmp_path / "mgpu", "modal_20261201_tgt", "p0g8-basketball")
    run.camera(8, 250, "TA-p8-n250-r1", 4.0, frames=16)
    before = analyse(tmp_path)
    assert before["basketball"]["targets"]["A"]["rows"]["camera8"]["speedup"] is None
    assert macros(before)["BbACamEightSpeed"] == "--"

    long_target_runs(tmp_path / "mgpu")
    after = analyse(tmp_path)
    data = after["basketball"]["targets"]["A"]
    one, row = data["baseline"], data["rows"]["camera8"]
    assert one["timed_steps"] == [1000, 2000] and 1000 < one["steps"] < 2000
    assert abs(row["speedup"]["mean"] - one["frame_s"] / 4.0) < 1e-12
    assert abs(row["speedup_original"]["mean"] - 40.0 / 4.0) < 1e-12
    found = macros(after)
    assert found["BbACamEightSpeed"] == rf"{one['frame_s'] / 4.0:.2f}$\times$"
    assert found["BbACamEightOrig"] == r"10.00$\times$"
    assert "gains" in found["AbstractA"] and "40.00~s" in found["OriginalSentence"]
    assert "interpolated between the timed 1000 and 2000 steps" in found["AResult"]


def test_a_configuration_timed_twice_uses_the_campaign_with_more_intervals(tmp_path):
    old = Run(tmp_path / "mgpu", "modal_20261129", "p0g8-basketball")
    old.camera(4, 62, "T-p4-r1", 9.0)
    for repeat in (1, 2, 3):
        old.frame(8, 500, 62, f"CT-w8-L62-r{repeat}", 1.0)  # faster, but 3 x 2 intervals
    new = Run(tmp_path / "mgpu", "modal_20261201_tgt", "p0g8-basketball")
    new.frame(8, 500, 62, "CT-w8-L62-long", 2.0, frames=48)  # 30 intervals
    scene = analyse(tmp_path)["basketball"]
    found = {s["campaign"]: s for s in scene["settings"] if s["split"] == "frame"}
    assert (found["p0"]["samples"], found["tgt"]["samples"]) == (6, 30)
    assert found["tgt"]["main"] and not found["p0"]["main"]
    assert scene["targets"]["B"]["rows"]["frame8"]["frame_s"]["mean"] == 2.0
    out = tmp_path / "settings.tex"
    target_outputs.settings_table(out, {"basketball": scene})
    assert "repeated$^{*}$" in out.read_text()


def test_each_campaign_calibrates_among_its_own_runs(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    alone = analyse(tmp_path)["basketball"]
    # Loads three times slower in the target campaign must not move the repeated rows.
    long_target_runs(tmp_path / "mgpu", ms=60.0)
    both = analyse(tmp_path)["basketball"]
    assert both["reference_calibration_ms_per_step"] == {"p0": 20.0, "tgt": 60.0}
    for key in ("camera4", "camera8", "frame4"):
        assert (both["targets"]["B"]["rows"][key]["frame_s"]
                == alone["targets"]["B"]["rows"][key]["frame_s"])
    assert set(p0.load_runs(Inputs(), tmp_path / "mgpu")["basketball"]["calibrations"]) == {
        tmp_path / "mgpu/modal_20261129/p0g8-basketball"}


def test_equal_work_divides_by_one_gpu_with_the_same_cameras_and_steps(tmp_path):
    repeated_runs(tmp_path / "mgpu")
    one_gpu_runs(tmp_path / "mgpu")
    rows = analyse(tmp_path)["basketball"]["efficiency"]
    found = {(r["split"], r["gpus"], r["steps"]): r for r in rows}
    assert set(found) == {("camera", 4, 62), ("frame", 4, 500)}
    assert abs(found["camera", 4, 62]["efficiency"]["mean"] - 4.0 / 1.0 / 4) < 1e-12
    assert abs(found["frame", 4, 500]["speedup"]["mean"] - 10.0 / 2.5) < 1e-12


def test_the_jump_sentence_names_rows_that_divide_by_different_baselines():
    def entry(split, test, ratio, kind):
        return {"scene": "Basketball", "split": split, "gpus": 8, "test_cc": test,
                "baselines": [kind] * 4, "ratios_calibrated": [{"mean": ratio}] * 5}

    camera = entry("Camera", 29.148, 6.0, "E-p1-v8")
    mix = entry(r"Mix $2\times4$", 29.147, 3.0, "E-p1-v4")
    sentence = target_text.jump_sentence([camera, mix])
    assert r"6.00$\times$" in sentence and r"3.00$\times$" in sentence
    assert "eight views" in sentence and "four views" in sentence
    assert target_text.jump_sentence([camera, entry(r"Mix $2\times4$", 29.10, 3.0, "E-p1-v4")]) == ""
    assert target_text.jump_sentence([camera, entry(r"Mix $2\times4$", 29.147, 3.0, "E-p1-v8")]) == ""
