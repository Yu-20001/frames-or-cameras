"""Repeated runs are picked up when present and leave the paper unchanged when absent."""

import json
import re

import mgpu_figs
import p0
import p0_text
import paper_tables
from make_all import ROOT, Inputs


MGPU = ROOT / "experiments/mgpu/results"
G0 = ROOT / "experiments/g0/results"
FIGURES = ROOT / "paper/figures"
# Earlier results that stand in for the repeated runs: new job name -> saved file.
SOURCES = {
    "T-p8": "modal_20261125/bench8-t/basketball/dp_b8N62_shard_c_20_T-p8.json",
    "CT-w8-L62": "modal_20261125/bench8-c/basketball/ho_N500L62_w8_c_50_C-w8-L62.json",
    "E-p1-v8": "modal_20261125/bench2-e/basketball/dp_b8N62_r1v8_shard_c_20_E-p1-v8.json",
}
# One-GPU baseline jobs of a p0g1 directory: job -> (saved-file pattern, result file name).
SINGLE = {
    "D-p1-n62": "dp_b1N62_shard_c_50_D-p1-n62",
    "E-p1-v4": "dp_b4N62_r1v4_shard_c_20_E-p1-v4",
    "E-p1-v8": "dp_b8N62_r1v8_shard_c_20_E-p1-v8",
    "C-seq-n125": "seq_N125_w1_c_50_C-seq-n125",
    "C-seq-n250": "seq_N250_w1_c_20_C-seq-n250",
    "C-seq-n500": "seq_N500_w1_c_20_C-seq-n500",
}


def load(name):
    return json.loads((FIGURES / f"{name}.json").read_text(encoding="utf-8"))


def source(job):
    found = list(MGPU.glob(SOURCES[job])) or list(MGPU.glob(
        f"modal_2026112[56]/*/basketball/*_{job.replace('CT-', 'C-')}.json"))
    return found[0]


def write_status(run, ids):
    rows = [{"id": i, "rc": 0, "seconds": 1.0, "skipped": False} for i in ids]
    (run / "status.json").write_text(json.dumps(rows))


def write_load(folder, ms=20.0):
    saved = json.loads(source("T-p8").read_text(encoding="utf-8"))
    saved["config"]["ranks"] = 1
    saved["timing"]["ms_per_step"] = ms
    (folder / "dp_b1N100_shard_c_6_L-head.json").write_text(json.dumps(saved))


def single_gpu_run(root, omit=()):
    """A p0g1 directory whose times differ from every earlier measurement."""
    run = root / "modal_20261129/p0g1-basketball"
    folder = run / "basketball"
    folder.mkdir(parents=True)
    write_load(folder)
    for job, name in SINGLE.items():
        if job in omit:
            continue
        found = sorted(MGPU.glob(f"modal_2026112[56]/*/basketball/*_{job}.json"))
        result = json.loads(found[0].read_text(encoding="utf-8"))
        steps = 62 if job.startswith(("D-", "E-")) else int(job.rsplit("n", 1)[1])
        seconds = steps * 0.03 * (int(job.rsplit("v", 1)[1]) if "-v" in job else 1)
        for row in result["per_frame"]:
            row["seconds"] = seconds
        result["timing"].update(frame_interval_s=seconds, frame_interval_median_s=seconds)
        (folder / f"{name}.json").write_text(json.dumps(result))
    write_status(run, ["L-head", *SINGLE])
    return run


def fake_run(root, scales=(9.0, 1.0, 1.2), baseline=True):
    """Calibration load and three repetitions per setting; the first camera job is the slow one."""
    if baseline:
        single_gpu_run(root)
    run = root / "modal_20261129/p0g8-test"
    folder = run / "basketball"
    folder.mkdir(parents=True)
    write_load(folder)
    order = ["L-head"]
    for repeat, scale in enumerate(scales, 1):
        for job, name in (("T-p8", f"dp_b8N62_shard_c_20_T-p8-r{repeat}"),
                          ("CT-w8-L62", f"ho_N500L62_w8_c_20_CT-w8-L62-r{repeat}"),
                          ("CT-w8-L62", f"hy_N124L62_f2b4_shard_c_20_HT-f2b4-r{repeat}")):
            result = json.loads(source(job).read_text(encoding="utf-8"))
            result["timing"]["frame_interval_s"] = scale
            if "HT-" in name:
                result["config"].update(N=124, L=62)
            (folder / f"{name}.json").write_text(json.dumps(result))
            order.append(name.rsplit("_", 1)[1])
    write_status(run, [*order, "L-tail"])
    return run


def entries(mgpu):
    repeated = p0.analyse(Inputs(), mgpu, G0, load("mgpu_summary"))
    return paper_tables.main_entries(load("tab_mgpu_test_speedup"), repeated), repeated


def test_run_directories_are_recognised_by_date(tmp_path):
    for name, expected in (("modal_20261126", False), ("modal_20261128", True),
                           ("modal_20261129b", True), ("modal_20261201", True)):
        assert mgpu_figs.is_p0_run(tmp_path / name / "run") is expected


def test_absent_runs_keep_the_first_timing_rows(tmp_path):
    rows, repeated = entries(tmp_path)
    assert repeated["rows"] == [] and len(rows) == 8
    assert not any(row["repeated"] or row["emulated"] for row in rows)
    assert p0.profile_rows(Inputs(), tmp_path) == []


def test_repeated_runs_replace_rows_and_add_mixed(tmp_path):
    fake_run(tmp_path)
    rows, repeated = entries(tmp_path)
    by_key = {(r["scene"], r["split"], r["gpus"]): r for r in rows}
    camera = by_key["Basketball", "Camera", 8]
    interval = camera["interval_raw"]
    # T-p8-r1 ran first and is the warm-up; the other settings keep all three runs.
    assert camera["repeated"] and interval["n"] == 2
    assert abs(interval["mean"] - 1.1) < 1e-9 and abs(interval["sd"] - 0.02 ** 0.5) < 1e-9
    assert camera["ratios_calibrated"][1]["sd"] > 0
    mixed = by_key["Basketball", r"Mix $2\times4$", 8]
    assert mixed["emulated"] and mixed["interval_calibrated"]["n"] == 3
    assert not by_key["Basketball", "Camera", 4]["repeated"]
    assert not by_key["Juggle", "Camera", 8]["repeated"]
    baseline = repeated["baselines"]["basketball"]
    assert {c["cameras"] for c in baseline["multiview"]} == {4, 8}
    out = tmp_path / "table.tex"
    paper_tables.main_table(out, rows)
    assert r"$\pm$" in out.read_text() and r"Mix $2\times4$" in out.read_text()


def test_repeated_runs_stay_out_of_the_earlier_analysis(tmp_path):
    fake_run(tmp_path)
    summary = mgpu_figs.summarize(Inputs(), tmp_path, G0)
    assert all(not data["settings"] for data in summary["scenes"].values())


def test_first_timed_job_of_a_launch_is_the_warm_up(tmp_path):
    fake_run(tmp_path)
    rows, repeated = entries(tmp_path)
    by_name = {r["name"]: r for r in repeated["rows"]}
    camera = by_name["T-p8"]
    assert [r["repeat"] for r in camera["warmup_runs"]] == [1]
    assert camera["warmup_raw_s"]["mean"] == 9.0
    assert [r["repeat"] for r in camera["runs"]] == [2, 3]
    assert by_name["CT-w8-L62"]["frame_s"]["n"] == 3 and not by_name["CT-w8-L62"]["warmup_runs"]
    out = tmp_path / "raw.tex"
    paper_tables.raw_table(out, rows)
    assert "Warm-up" in out.read_text() and "9.00" in out.read_text()


def test_warm_up_follows_job_order_and_resumed_launches():
    order = [{"id": i, "skipped": False} for i in ("L-head", "HT-f2b4-r1", "T-p8-r1")]
    assert p0.warmup_jobs(order) == {"HT-f2b4-r1"}
    order[1]["skipped"] = True
    assert p0.warmup_jobs(order) == {"HT-f2b4-r1", "T-p8-r1"}


def test_timings_without_a_job_order_are_not_used(tmp_path):
    (fake_run(tmp_path) / "status.json").unlink()
    inputs = Inputs()
    repeated = p0.analyse(inputs, tmp_path, G0, load("mgpu_summary"))
    assert repeated["rows"] == []
    assert any("status.json" in name for name in inputs.missing)


def test_baselines_come_only_from_the_same_type_runs(tmp_path):
    fake_run(tmp_path)
    _, repeated = entries(tmp_path)
    baseline = repeated["baselines"]["basketball"]
    assert [p["steps"] for p in baseline["time_curve"]] == [62, 125, 250, 500]
    paths = [p["path"] for p in baseline["time_curve"]]
    paths += [p for c in baseline["multiview"] for p in c["timing_paths"]]
    assert all("p0g1-basketball" in p for p in paths)
    # 62 steps at 30 ms with calibration equal to the reference.
    assert abs(baseline["time_curve"][0]["frame_s"] - 62 * 0.03) < 1e-9
    fixed = repeated["fixed_work"]["basketball"]["8"]
    assert abs(fixed["speedup"]["mean"] - (62 * 0.24 / 1.0 + 62 * 0.24 / 1.2) / 2) < 1e-9
    assert abs(fixed["efficiency"]["mean"] - fixed["speedup"]["mean"] / 8) < 1e-9
    assert "4" not in repeated["fixed_work"]["basketball"]


def test_no_rows_without_complete_same_type_baselines(tmp_path):
    for case, omit in (("none", None), ("partial", ("C-seq-n500",))):
        root = tmp_path / case
        fake_run(root, baseline=False)
        if omit:
            single_gpu_run(root, omit)
        rows, repeated = entries(root)
        assert repeated["rows"] == [] and not any(r["repeated"] for r in rows)


def scores(run, name, offset, frames=range(1, 50)):
    folder = run.parent / "eval"
    folder.mkdir(exist_ok=True)
    emulated = json.loads((G0 / "basketball/wfcN124L62b4_50_cc.json").read_text())
    rows = [{"frame": r["frame"], **{m: r[m] + offset for m in mgpu_figs.METRICS}}
            for r in emulated["per_frame"] if r["frame"] in frames]
    (folder / f"{name}_eval.json").write_text(json.dumps(
        {"seq": "basketball", "source": "x/hy_N124L62_f2b4_shard_c_50_H-f2b4", "per_frame": rows}))


def test_offline_scores_replace_emulated_mixed_quality(tmp_path):
    run = fake_run(tmp_path)
    scores(run, "H-f2b4", 0.5, frames=range(1, 30))
    rows, repeated = entries(tmp_path)
    mixed = next(r for r in rows if r["split"].startswith("Mix"))
    assert mixed["emulated"] and not mixed["scored"] and repeated["hardware_check"] == []
    scores(run, "H-f2b4", 0.5)
    rows, repeated = entries(tmp_path)
    mixed = next(r for r in rows if r["split"].startswith("Mix"))
    assert mixed["scored"] and not mixed["emulated"]
    check, = repeated["hardware_check"]
    for metric in mgpu_figs.METRICS:
        assert abs(check[metric]["mean_difference"] - 0.5) < 1e-9
        assert abs(check[metric]["max_frame_difference"] - 0.5) < 1e-9
        assert abs(check[metric]["hardware"] - check[metric]["emulated"] - 0.5) < 1e-9
    out = tmp_path / "table.tex"
    paper_tables.main_table(out, rows)
    assert paper_tables.SCORED_QUALITY in out.read_text()


def profile_run(root):
    run = root / "modal_20261129/p0g8-basketball-prof"
    folder = run / "basketball"
    folder.mkdir(parents=True)
    write_load(folder)
    order = []
    for repeat in (1, 2):
        for mode in ("pf", "nopf"):
            job = f"T-p8-prof-{mode}-r{repeat}"
            result = json.loads(source("T-p8").read_text(encoding="utf-8"))
            scale = 100 if job == "T-p8-prof-pf-r1" else 1
            ranks = [{k: scale * 1.0 for k in mgpu_figs.SEGMENTS} for _ in range(8)]
            for rank, row in enumerate(ranks):
                row["allreduce"] = scale * (2.0 + rank)
            result["timing"].update(ms_per_step=scale * 20.0, load_s=0.5,
                                    segments_ms={"per_rank": ranks})
            (folder / f"dp_b8N62_shard_c_20_{job}.json").write_text(json.dumps(result))
            order.append(job)
    write_status(run, ["L-head", *order, "L-tail"])


def test_profile_splits_computation_transfer_and_wait(tmp_path):
    profile_run(tmp_path)
    rows = p0.profile_rows(Inputs(), tmp_path)
    assert [(r["prefetch"], r["n"]) for r in rows] == [(True, 1), (False, 2)]
    for row in rows:
        assert row["ms_per_step"] == 20.0 and len(row["ranks"]) == 8
        rank = row["ranks"][7]
        assert (rank["compute_ms"], rank["transfer_ms"], rank["wait_ms"]) == (6.0, 2.0, 7.0)
    out = tmp_path / "profile.tex"
    paper_tables.profile_table(out, rows)
    assert r"\label{tab:p0-profile}" in out.read_text()
    sentence = p0_text.profile_macro(rows)
    assert "6.0--6.0~ms of computation" in sentence and "Without prefetching" in sentence
    assert p0_text.profile_macro([]) == ""


def test_step_time_verdict_follows_the_values():
    def sentence(eight):
        repeated = {"rows": [{"scene": "basketball", "split": "Camera", "gpus": 8,
                              "frame_s": {"sd": None}, "warmup_raw_s": None, "raw_s": {}}],
                    "step_time": {"basketball": {"4": {"mean": 20.0, "n": 2},
                                                 "8": {"mean": eight, "n": 2}}}}
        return p0_text.campaign_macros([], repeated)["StepTime"]

    assert "does not recur" in sentence(20.1)
    assert "does not recur" not in sentence(25.0) and "recurs" in sentence(25.0)


def mix_entry(scene, split, gpus, interval, ratios):
    return {"scene": scene, "split": split, "gpus": gpus, "repeated": True,
            "interval_calibrated": {"mean": interval},
            "ratios_calibrated": [{"mean": r} for r in ratios]}


def mix_entries(juggle_mix_zero):
    """Two videos listed in opposite orders: juggle first at four GPUs, basketball first at eight."""
    two, wide = r"Mix $2\times2$", r"Mix $2\times4$"
    return [mix_entry("Juggle", two, 4, 1.5, [juggle_mix_zero, 2.1, 2.0, 1.9, 1.8]),
            mix_entry("Basketball", "Camera", 4, 1.0, [3.4] * 5),
            mix_entry("Basketball", two, 4, 1.1, [2.7] * 5),
            mix_entry("Juggle", "Camera", 4, 1.2, [2.9] * 5),
            mix_entry("Basketball", wide, 8, 1.4, [5.5] * 5),
            mix_entry("Juggle", wide, 8, 1.9, [4.4] * 5),
            mix_entry("Juggle", "Camera", 8, 1.6, [5.0] * 5),
            mix_entry("Basketball", "Camera", 8, 1.3, [6.0] * 5)]


def test_mixed_values_stay_next_to_the_camera_values_of_their_video():
    found = p0_text.mix_macros(mix_entries(2.2))
    x = r"$\times$"
    two, wide = r"($2\times2$)", r"($2\times4$)"
    assert (f"on basketball, 2.70{x} {two} against 3.40{x} on four GPUs, and 5.50{x} {wide} "
            f"against 6.00{x} on eight GPUs; on juggle, 2.10{x} {two} against 2.90{x} on four "
            f"GPUs, and 4.40{x} {wide} against 5.00{x} on eight GPUs.") in found["MixSpeedup"]
    assert (f"on basketball, 1.10~s {two} against 1.00~s on four GPUs, and 1.40~s {wide} against "
            f"1.30~s on eight GPUs; on juggle, 1.50~s {two} against 1.20~s on four GPUs, and "
            f"1.90~s {wide} against 1.60~s on eight GPUs.") in found["MixInterval"]
    change = r"on basketball 8--10\% longer; on juggle 19--25\% longer"
    assert change in found["MixInterval"] and change in found["MixConclusion"]
    model = found["MixModel"]
    assert model.index("on basketball") < model.index(f"5.50{x}") < model.index(f"6.00{x}")
    assert model.index(f"6.00{x}") < model.index("on juggle") < model.index(f"4.40{x}")
    assert model.index(f"4.40{x}") < model.index(f"5.00{x}")
    assert "none is ahead" in found["MixSpeedup"]
    assert "none beats the camera split" in found["MixShort"]
    assert "no mixed split beats" in found["MixAbstract"]


def test_a_winning_mixed_cell_is_named():
    found = p0_text.mix_macros(mix_entries(4.5))
    x = r"$\times$"
    named = (r"in 1 of 20 matched-quality comparisons (juggle, $2\times2$ on four GPUs at "
             rf"$\epsilon=0.00$~dB: 4.50{x} against 2.90{x})")
    for name in ("MixAbstract", "MixShort", "MixSpeedup", "MixConclusion"):
        assert named in found[name], name


def test_every_winning_cell_is_listed_including_training():
    entries = mix_entries(4.5)
    entries[4]["ratios_calibrated"][4] = {"mean": 6.5}
    sentence = p0_text.mix_macros(entries)["MixAbstract"]
    x = r"$\times$"
    assert "in 2 of 20" in sentence
    assert (r"(basketball, $2\times4$ on eight GPUs on training PSNR: "
            rf"6.50{x} against 6.00{x}; juggle, ") in sentence
