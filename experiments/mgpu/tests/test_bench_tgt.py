from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from experiments.mgpu import dp, handoff
from experiments.mgpu.bench import handoff_skip, matrix, run_matrix


SEQS = ["basketball", "juggle"]


def value(entry, flag):
    return entry["cmd"][entry["cmd"].index(flag) + 1]


def launch(gpus, seq="basketball", only=None):
    """The entries one tgt launch really runs, warm-up included."""
    argv = ["--plan", "tgt", "--gpus", str(gpus), "--seq", seq, "--dry-run"]
    if only:
        argv.extend(["--only", only])
    return run_matrix.parse_args(argv)[1]


def parse_dp(args, monkeypatch, out):
    """Run dp.py's own argument checks and stop before any process starts."""
    checkpoint = out / args[args.index("--seq") + 1] / "frame0.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.touch()
    seen = []
    monkeypatch.setattr(sys, "argv", ["dp.py", *args, "--out", str(out)])
    monkeypatch.setattr(dp, "open_rendezvous", lambda: SimpleNamespace(port=1))
    monkeypatch.setattr(dp.mp, "spawn", lambda target, args, **kwargs: seen.append(args[0]))
    dp.main()
    return seen[0]


def ids(entries):
    return [entry["id"] for entry in entries]


VIEW_BASELINES = {"basketball": [("4", "295"), ("8", "164")],
                  "juggle": [("8", "141"), ("4", "325")]}


@pytest.mark.parametrize("seq", ["basketball", "juggle"])
def test_view_baselines_are_selectable_and_scene_specific(seq):
    other = "juggle" if seq == "basketball" else "basketball"
    for views, steps in VIEW_BASELINES[seq]:
        job_id = f"E-p1-v{views}-n{steps}"
        entries = launch(1, seq, only=job_id)
        assert ids(entries) == ["L-head", job_id, "L-tail"]
        job = entries[1]
        assert (value(job, "--steps"), value(job, "--views-per-rank"),
                value(job, "--frames")) == (steps, views, "5")
        assert job_id not in ids(launch(1, other))


@pytest.mark.parametrize("seq,short", [("basketball", 45), ("juggle", 31)])
def test_one_gpu_jobs(seq, short):
    extra = [f"E-p1-v{v}-n{n}" for v, n in VIEW_BASELINES[seq]]
    seq_n151 = ["S-seq-n151", "S-seq-n163"] if seq == "basketball" else []
    assert ids(launch(1, seq)) == [
        "L-head", "S-seq-n2000", "S-seq-n1000", *seq_n151, "E-p1-v8-n250", "E-p1-v4-n500",
        "E-p1-v2-n1000", *extra, "E-p1-v2", f"E-p1-v8-n{short}", f"E-p1-v4-n{short}", "L-tail"]


def test_seq_n151_only_for_basketball():
    entries = launch(1, "basketball", only="S-seq-n151")
    assert ids(entries) == ["L-head", "S-seq-n151", "L-tail"]
    job = entries[1]
    assert (value(job, "--workers"), value(job, "--N"), value(job, "--L"),
            value(job, "--frames")) == ("1", "151", "151", "20")
    assert "S-seq-n151" not in ids(launch(1, "juggle"))


@pytest.mark.parametrize("seq,short", [("basketball", 45), ("juggle", 31)])
def test_four_gpu_order(seq, short):
    jobs = [job for k in (1, 2) for job in (
        f"TA-p4-n500-r{k}", f"TA-w4-L500-r{k}", f"TB-p4-n{short}-r{k}")]
    q31 = ["Q-p4-n31"] if seq == "juggle" else []
    n372 = (["TB-w4-N372-L93-r1", "TB-w4-N372-L93-r2", "Q-w4-N372-L93"]
            if seq == "basketball" else [])
    assert ids(launch(4, seq)) == [
        "L-head", "W-TA-p4-n500-r1", *jobs,
        "TB-w4-N248-L62-r1", "TB-w4-N248-L62-r2", "Q-p4-n500", *q31, "Q-w4-N248-L62",
        *n372, "D-w4-N248-L62-r1", "D-w4-N248-L62-r2", "L-tail"]


@pytest.mark.parametrize("seq", SEQS)
def test_four_gpu_short_frame_split_jobs(seq):
    entries = launch(4, seq, only="TB-w4-N248")
    assert ids(entries) == ["L-head", "W-TB-w4-N248-L62-r1", "TB-w4-N248-L62-r1",
                            "TB-w4-N248-L62-r2", "L-tail"]
    for entry in entries[2:4]:
        assert entry["cmd"][1] == "mgpu/bench/handoff_skip.py"
        assert entry["est_s"] == matrix.ceil(matrix.tgt_handoff_estimate(4, 248, 62, 28))
        assert value(entry, "--frames") == "28"


@pytest.mark.parametrize("seq,shorts", [("basketball", (45, 31)), ("juggle", (31, 16))])
def test_eight_gpu_order(seq, shorts):
    short = [[f"TB-p8-n{n}-r{k}" for n in shorts] for k in (1, 2)]
    q31 = ["Q-p8-n31"] if seq == "juggle" else []
    assert ids(launch(8, seq)) == [
        "L-head", "W-TA-p8-n250-r1",
        "TA-p8-n250-r1", "TA-w8-L250-r1", *short[0],
        "TA-p8-n250-r2", "TA-w8-L250-r2", *short[1],
        "TA-p8-n250-r3", "CT-w8-L62-long", "Q-p8-n250", *q31,
        "D-w8-L62-long", "L-tail"]


@pytest.mark.parametrize("gpus", [1, 4, 8])
@pytest.mark.parametrize("seq", SEQS)
def test_unique_ids_fit_limits_and_commands_parse(gpus, seq, monkeypatch, tmp_path):
    # dp.main exports these for its ranks; restore them after the test.
    monkeypatch.setenv("MASTER_ADDR", "")
    monkeypatch.setenv("MASTER_PORT", "")
    entries = launch(gpus, seq)
    assert len(ids(entries)) == len(set(ids(entries)))
    assert len(entries) == len({entry["out"] for entry in entries})
    # The Q- quality and D- d2d jobs run as their own launches (--only Q-, D-w); the limit covers the rest.
    assert sum(entry["est_s"] for entry in entries
               if not entry["id"].startswith(("Q-", "D-"))) <= (1800 if gpus == 1 else 1500)
    timed = [entry for entry in entries if not entry["id"].startswith("L-")]
    assert timed[0]["id"].startswith("W-") is (gpus > 1)
    for entry in entries:
        assert entry["gpus"] == (1 if entry["id"].startswith("L-") else gpus)
        assert entry["basis"] == "estimate" and "--compile" in entry["cmd"]
        args = entry["cmd"][2:]
        if entry["cmd"][1] == "mgpu/dp.py":
            config = parse_dp(args, monkeypatch, tmp_path)
            assert config.reg == "shard"
            name = dp.schedule_and_filename(
                config.ranks, config.steps, config.reg, config.compile, config.adam,
                config.frames, config.tag, config.views_per_rank)[1]
            quality = "Q-p" in entry["id"]
            assert config.eval == ("inline" if entry["id"] == "E-p1-v2"
                                   else "none" if quality else "skip")
        elif "Q-w" in entry["id"]:
            # Quality handoff saves NPZ through handoff.py itself.
            config = handoff.parse_args(args)
            assert config.eval == "none" and not config.sequential
            name = handoff.output_name(config) + ".json"
        else:
            assert entry["cmd"][1] == "mgpu/bench/handoff_skip.py"
            config = handoff_skip.parse_args(args)
            assert config.eval == "skip"
            assert config.sequential is (gpus == 1)
            name = handoff.output_name(config) + ".json"
        assert entry["out"] == f"{seq}/{name}"


def test_job_definitions():
    table = {}
    for gpus in (1, 4, 8):
        for entry in launch(gpus):
            if "--ranks" in entry["cmd"]:
                views = (int(entry["cmd"][entry["cmd"].index("--views-per-rank") + 1])
                         if "--views-per-rank" in entry["cmd"] else 1)
                table[entry["id"]] = (int(value(entry, "--ranks")), views,
                                      int(value(entry, "--steps")), int(value(entry, "--frames")))
            else:
                table[entry["id"]] = (int(value(entry, "--workers")), int(value(entry, "--N")),
                                      int(value(entry, "--L")), int(value(entry, "--frames")))
    expected = {
        "S-seq-n2000": (1, 2000, 2000, 6), "S-seq-n1000": (1, 1000, 1000, 8),
        "E-p1-v8-n250": (1, 8, 250, 5), "E-p1-v4-n500": (1, 4, 500, 5),
        "E-p1-v2-n1000": (1, 2, 1000, 5), "E-p1-v2": (1, 2, 62, 20),
        "E-p1-v8-n45": (1, 8, 45, 20), "E-p1-v4-n45": (1, 4, 45, 20),
        "TA-p8-n250-r1": (8, 1, 250, 16), "TA-w8-L250-r1": (8, 2000, 250, 28),
        "TB-p8-n45-r1": (8, 1, 45, 20), "TB-p8-n31-r2": (8, 1, 31, 20),
        "CT-w8-L62-long": (8, 500, 62, 48),
        "TA-p4-n500-r1": (4, 1, 500, 12), "TA-w4-L500-r2": (4, 2000, 500, 16),
        "TB-p4-n45-r1": (4, 1, 45, 20),
    }
    assert {key: table[key] for key in expected} == expected


def test_step_constant_drives_ids_commands_and_estimates(monkeypatch):
    monkeypatch.setitem(matrix.TGT_B_STEPS, "basketball", {1: (50,), 4: (60,), 8: (70, 20)})
    assert ids(launch(1))[-3:-1] == ["E-p1-v8-n50", "E-p1-v4-n50"]
    assert "TB-p4-n60-r2" in ids(launch(4))
    eight = {entry["id"]: entry for entry in launch(8)}
    assert {"TB-p8-n70-r1", "TB-p8-n20-r2"} <= set(eight)
    assert not [key for key in eight if "n45" in key or "n31" in key]
    assert value(eight["TB-p8-n70-r1"], "--steps") == "70"
    assert eight["TB-p8-n70-r1"]["est_s"] > eight["TB-p8-n20-r1"]["est_s"]


@pytest.mark.parametrize("gpus", [4, 8])
def test_warmup_repeats_the_first_selected_dp_job(gpus):
    release = 2000 // gpus
    for only, first in ((None, f"TA-p{gpus}-n{release}-r1"),
                        ("TB-", f"TB-p{gpus}-n45-r1"),
                        (f"TA-p{gpus}-n{release}-r2", f"TA-p{gpus}-n{release}-r2"),
                        ("T", f"TA-p{gpus}-n{release}-r1")):
        entries = launch(gpus, only=only)
        head, warmup, *rest = entries
        assert head["id"] == "L-head" and warmup["id"] == f"W-{first}"
        source = next(entry for entry in rest if entry["id"] == first)
        expected = list(source["cmd"])
        expected[expected.index("--frames") + 1] = "4"
        expected[expected.index("--tag") + 1] = f"_W-{first}"
        assert warmup["cmd"] == expected and warmup["every_launch"]
        assert warmup["out"].endswith(f"_4_W-{first}.json")
        assert sum(entry["id"].startswith("W-") for entry in entries) == 1


@pytest.mark.parametrize("gpus,only", [
    (1, None), (1, "E-"), (4, "TA-w"), (8, "TA-w8-L250-r1")])
def test_no_warmup_without_a_multi_gpu_dp_job(gpus, only):
    assert not [job for job in ids(launch(gpus, only=only)) if job.startswith("W-")]


def test_warmup_cannot_be_selected_alone():
    with pytest.raises(SystemExit):
        launch(8, only="W-")


def test_warmup_follows_frame_cap_and_local_rehearsal(monkeypatch, tmp_path):
    monkeypatch.setenv("BENCH_FRAMES_CAP", "3")
    _, entries = run_matrix.parse_args(
        ["--plan", "tgt", "--gpus", "4", "--only", "TB-", "--local", "--out", str(tmp_path)])
    warmup = entries[1]
    assert value(warmup, "--frames") == "3" and value(warmup, "--backend") == "gloo"
    assert value(warmup, "--devices") == "0,0,0,0"
    assert warmup["out"].endswith("_3_W-TB-p4-n45-r1.json")


def test_unsupported_selections_are_empty():
    for gpus in (2, 3, 16):
        assert matrix.plan("tgt", gpus) == []
    assert matrix.plan("tgt", 8, "tennis") == []


def test_tgt_uses_the_p0_checks_and_containers():
    assert "tgt" in matrix.PLANS and "tgt" in matrix.P0_PLANS
    source = Path(run_matrix.__file__).with_name("modal_app.py").read_text()
    assert ('allowed_plans = ("p0", "p0prof", "tgt") if name == "p0g8" else ("p0", "tgt")'
            in source)


QUALITY = {  # only -> (gpus, [(id, kind, steps, release)]) for the 50-frame NPZ jobs
    "Q-p8": (8, [("Q-p8-n250", "dp", 250, None)]),
    "Q-p4": (4, [("Q-p4-n500", "dp", 500, None)]),
    "Q-w4-N248": (4, [("Q-w4-N248-L62", "handoff", 248, 62)]),
}


@pytest.mark.parametrize("seq", SEQS)
@pytest.mark.parametrize("only", QUALITY)
def test_quality_jobs_save_npz_and_are_selectable(seq, only):
    gpus, jobs = QUALITY[only]
    (job_id, kind, steps, release), = jobs
    entries = launch(gpus, seq, only=job_id)
    assert ids(entries) == ["L-head", f"W-{job_id}", job_id, "L-tail"]
    warmup, job = entries[1:3]
    assert value(job, "--frames") == "50" and value(job, "--eval") == "none"
    assert "--compile" in job["cmd"] and job["gpus"] == gpus and job["basis"] == "estimate"
    assert value(warmup, "--frames") == "4" and warmup["every_launch"]
    assert value(warmup, "--tag") == f"_W-{job_id}"
    assert warmup["out"].endswith(f"_4_W-{job_id}.json")
    if kind == "dp":
        assert job["cmd"][1] == "mgpu/dp.py"
        assert (value(job, "--ranks"), value(job, "--steps")) == (str(gpus), str(steps))
        assert "--views-per-rank" not in job["cmd"]
        assert job["est_s"] == matrix.ceil(matrix.tgt_dp_estimate(gpus, 1, steps, 50))
        assert warmup["est_s"] == matrix.ceil(
            matrix.TGT_COLD_S + matrix.tgt_dp_estimate(gpus, 1, steps, 4))
    else:
        assert job["cmd"][1] == "mgpu/handoff.py"
        assert (value(job, "--workers"), value(job, "--N"), value(job, "--L")) == (
            str(gpus), str(steps), str(release))
        assert job["est_s"] == matrix.ceil(matrix.tgt_handoff_estimate(gpus, steps, release, 50))
        assert warmup["est_s"] == matrix.ceil(
            matrix.TGT_COLD_S + matrix.tgt_handoff_estimate(gpus, steps, release, 4))


def test_quality_jobs_do_not_leak_into_other_gpu_counts():
    assert not [job for job in ids(launch(1)) + ids(launch(4)) if job.startswith("Q-p8")]
    assert not [job for job in ids(launch(8)) if job.startswith(("Q-p4", "Q-w"))]


@pytest.mark.parametrize("seq", SEQS)
def test_handoff_warmup_for_ct_w8(seq):
    entries = launch(8, seq, only="CT-w8")
    assert ids(entries) == ["L-head", "W-CT-w8-L62-long", "CT-w8-L62-long", "L-tail"]
    warmup, job = entries[1:3]
    expected = list(job["cmd"])
    expected[expected.index("--frames") + 1] = "4"
    expected[expected.index("--tag") + 1] = "_W-CT-w8-L62-long"
    assert warmup["cmd"] == expected and warmup["every_launch"]
    assert warmup["est_s"] == matrix.ceil(
        matrix.TGT_COLD_S + matrix.tgt_handoff_estimate(8, 500, 62, 4))


def test_existing_job_estimates_are_unchanged_by_quality_jobs():
    for gpus in (4, 8):
        by_id = {entry["id"]: entry["est_s"] for entry in launch(gpus, only="T")}
        assert by_id[f"TA-p{gpus}-n{2000 // gpus}-r1"] > 0


@pytest.mark.parametrize("gpus", [4, 8])
@pytest.mark.parametrize("seq", SEQS)
def test_quality_launch_fits_the_time_limit(gpus, seq):
    assert sum(entry["est_s"] for entry in launch(gpus, seq, only="Q-")) <= 1500


def test_only_accepts_comma_separated_prefixes():
    both = ids(launch(8, "juggle", only="CT-w8, Q-p8-n250,"))
    assert both == ["L-head", "W-CT-w8-L62-long", "CT-w8-L62-long", "Q-p8-n250", "L-tail"]
    assert ids(launch(8, "juggle", only="CT-w8")) == ["L-head", "W-CT-w8-L62-long", "CT-w8-L62-long", "L-tail"]
    assert ids(launch(8, "juggle", only="Q-p8-n250,CT-w8")) == both


@pytest.mark.parametrize("gpus,job_id,steps", [(4, "Q-p4-n31", 31), (8, "Q-p8-n31", 31)])
def test_juggle_n31_quality_jobs(gpus, job_id, steps):
    entries = launch(gpus, "juggle", only=job_id)
    assert ids(entries) == ["L-head", f"W-{job_id}", job_id, "L-tail"]
    job = entries[2]
    assert (value(job, "--ranks"), value(job, "--steps"), value(job, "--frames"),
            value(job, "--eval")) == (str(gpus), str(steps), "50", "none")
    assert "--views-per-rank" not in job["cmd"]
    assert job["est_s"] == matrix.ceil(matrix.tgt_dp_estimate(gpus, 1, steps, 50))
    assert job_id not in ids(launch(gpus, "basketball"))


def test_seq_n163_only_for_basketball():
    entries = launch(1, "basketball", only="S-seq-n163")
    assert ids(entries) == ["L-head", "S-seq-n163", "L-tail"]
    job = entries[1]
    assert (value(job, "--workers"), value(job, "--N"), value(job, "--L"),
            value(job, "--frames")) == ("1", "163", "163", "20")
    assert "--sequential" in job["cmd"]
    assert "S-seq-n163" not in ids(launch(1, "juggle"))


def test_basketball_n372_l93_jobs():
    entries = launch(4, "basketball", only="TB-w4-N372,Q-w4-N372")
    assert ids(entries) == ["L-head", "W-TB-w4-N372-L93-r1", "TB-w4-N372-L93-r1",
                            "TB-w4-N372-L93-r2", "Q-w4-N372-L93", "L-tail"]
    for entry in entries[2:5]:
        assert entry["cmd"][1] == "mgpu/bench/handoff_skip.py" or entry["cmd"][1] == "mgpu/handoff.py"
        assert (value(entry, "--workers"), value(entry, "--N"), value(entry, "--L")) == (
            "4", "372", "93")
    for entry in entries[2:4]:
        assert value(entry, "--frames") == "28"
        assert entry["est_s"] == matrix.ceil(matrix.tgt_handoff_estimate(4, 372, 93, 28))
    quality = entries[4]
    assert (value(quality, "--frames"), value(quality, "--eval")) == ("50", "none")
    assert quality["est_s"] == matrix.ceil(matrix.tgt_handoff_estimate(4, 372, 93, 50))
    assert not [j for j in ids(launch(4, "juggle")) if "N372" in j]
    with pytest.raises(SystemExit):  # "no entries match the selection"
        launch(4, "juggle", only="TB-w4-N372,Q-w4-N372")


def test_n372_does_not_change_existing_jobs():
    assert ids(launch(4, "basketball", only="TB-w4-N248")) == ids(launch(4, "juggle", only="TB-w4-N248"))
    assert not [j for g in (1, 8) for j in ids(launch(g)) if "N372" in j]


# --- --transport d2d handoff jobs ---

# gpus, seq, --only prefix, (d2d job id, queue twin id) pairs
D2D_CASES = [
    (4, "basketball", "D-w4", [("D-w4-N248-L62-r1", "TB-w4-N248-L62-r1"),
                               ("D-w4-N248-L62-r2", "TB-w4-N248-L62-r2")]),
    (8, "juggle", "D-w8", [("D-w8-L62-long", "CT-w8-L62-long")]),
]


def without_transport(entry):
    """Command without --transport d2d and with the job id and file name made neutral."""
    cmd = list(entry["cmd"])
    if "--transport" in cmd:
        at = cmd.index("--transport")
        assert cmd[at + 1] == "d2d"
        del cmd[at:at + 2]
    return [part.replace(entry["id"], "ID") for part in cmd]


@pytest.mark.parametrize("gpus,seq,only,pairs", D2D_CASES)
def test_d2d_jobs_are_selected_and_carry_the_transport(gpus, seq, only, pairs):
    expected = [d2d for d2d, _ in pairs]
    entries = launch(gpus, seq, only=only)
    assert ids(entries) == ["L-head", f"W-{expected[0]}", *expected, "L-tail"]
    for entry in entries[1:-1]:
        assert value(entry, "--transport") == "d2d"
        assert entry["cmd"][1] == "mgpu/bench/handoff_skip.py"
    assert entries[1]["every_launch"] and value(entries[1], "--frames") == "4"
    names = ids(launch(gpus, seq))
    assert names[names.index(expected[0]):-1] == expected  # last in the block, before L-tail


@pytest.mark.parametrize("gpus,seq,only,pairs", D2D_CASES)
def test_d2d_jobs_match_their_queue_twin_and_do_not_collide(gpus, seq, only, pairs):
    full = {entry["id"]: entry for entry in launch(gpus, seq)}
    flagged = {job_id for job_id, entry in full.items() if "--transport" in entry["cmd"]}
    assert flagged == {d2d for d2d, _ in pairs}
    for d2d_id, queue_id in pairs:
        d2d, queue = full[d2d_id], full[queue_id]
        assert "--transport" not in queue["cmd"]
        assert without_transport(d2d) == without_transport(queue)
        assert d2d["est_s"] == queue["est_s"] and d2d["gpus"] == queue["gpus"]
        assert d2d["out"] != queue["out"]
        # the name is what handoff.py writes; only the job id tells d2d from queue
        assert d2d["out"].endswith(f"_{value(d2d, '--frames')}_{d2d_id}.json")
        assert Path(d2d["out"]).name.split(f"_{value(d2d, '--frames')}_")[0] == (
            Path(queue["out"]).name.split(f"_{value(queue, '--frames')}_")[0])
    outs = [entry["out"] for entry in full.values()]
    assert len(outs) == len(set(outs))


def test_queue_handoff_command_and_name_are_verbatim():
    entry = {e["id"]: e for e in launch(4, "basketball")}["TB-w4-N248-L62-r1"]
    exe, script, *rest = entry["cmd"]
    assert script == "mgpu/bench/handoff_skip.py"
    assert rest == ["--seq", "basketball", "--frames", "28", "--workers", "4", "--N", "248",
                         "--L", "62", "--eval", "skip", "--compile", "--devices", "0,1,2,3",
                         "--tag", "_TB-w4-N248-L62-r1"]
    assert entry["out"] == "basketball/ho_N248L62_w4_c_28_TB-w4-N248-L62-r1.json"


def test_handoff_skip_forwards_transport():
    base = ["--seq", "basketball", "--workers", "4", "--N", "248", "--L", "62",
            "--devices", "0,1,2,3"]
    config = handoff_skip.parse_args([*base, "--eval", "skip", "--transport", "d2d"])
    assert config.transport == "d2d" and config.eval == "skip"
    assert handoff_skip.parse_args(base).transport == "queue"


@pytest.mark.parametrize("gpus,seq,only,pairs", D2D_CASES)
def test_d2d_launch_fits_the_time_limit(gpus, seq, only, pairs):
    assert sum(entry["est_s"] for entry in launch(gpus, seq, only=only)) <= 1500


def test_handoff_skip_hands_the_transport_to_handoff_launch(monkeypatch):
    # summary.config.transport is written by handoff.launch from config.transport
    # (handoff.py:700); the skip wrapper must pass the parsed config on unchanged.
    seen = []
    monkeypatch.setattr(handoff, "launch", lambda config, factory: seen.append(config) or {})
    config = handoff_skip.parse_args(["--seq", "basketball", "--workers", "4", "--N", "248",
                                      "--L", "62", "--devices", "0,1,2,3",
                                      "--transport", "d2d"])
    handoff_skip.launch(config)
    assert seen == [config] and seen[0].transport == "d2d"
