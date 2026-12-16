import json
from pathlib import Path
import re
import sys

import pytest

from experiments.mgpu import handoff, hybrid
from experiments.mgpu.bench import handoff_skip, matrix, run_matrix
from experiments.mgpu.tests.test_handoff import FakeTrainer, config_for


MODAL_APP = Path(run_matrix.__file__).with_name("modal_app.py")


def value(entry, flag):
    return entry["cmd"][entry["cmd"].index(flag) + 1]


def ids(name, gpus, seq="basketball"):
    return [entry["id"] for entry in matrix.plan(name, gpus, seq)]


@pytest.mark.parametrize("seq", ["basketball", "juggle"])
def test_p0_job_order(seq):
    assert ids("p0", 1, seq) == [
        "L-head", "E-p1-v4", "E-p1-v8", "D-p1-n62",
        "C-seq-n125", "C-seq-n250", "C-seq-n500", "L-tail"]
    assert ids("p0", 4, seq) == ["L-head", *(
        f"{job}-r{k}" for k in (1, 2, 3) for job in ("T-p4", "CT-w4-L125", "HT-f2b2")
    ), "H-f2b2", "L-tail"]
    assert ids("p0", 8, seq) == ["L-head", *(
        f"{job}-r{k}" for k in (1, 2, 3)
        for job in ("T-p8", "CT-w8-L62", "HT-f2b4", "HT-f4b2")
    ), "H-f2b4", "H-f4b2", "L-tail"]


def test_p0_unsupported_selections_are_empty():
    for gpus in (2, 3):
        assert matrix.plan("p0", gpus) == []
    assert matrix.plan("p0", 8, "tennis") == []
    assert matrix.plan("p0prof", 4) == []
    assert matrix.plan("p0prof", 8, "juggle") == []


def test_p0_single_card_jobs_keep_existing_definitions():
    full = {entry["id"]: entry for entry in matrix.plan("full", 8)}
    for entry in matrix.plan("p0", 1)[1:-1]:
        assert entry["cmd"] == full[entry["id"]]["cmd"]
        assert entry["out"] == full[entry["id"]]["out"]


@pytest.mark.parametrize("name,gpus", [("p0", 1), ("p0", 4), ("p0", 8), ("p0prof", 8)])
def test_p0_commands_parse_and_names_match(name, gpus):
    entries = matrix.plan(name, gpus)
    assert len(entries) == len({entry["out"] for entry in entries})
    assert [entry.get("every_launch", False) for entry in entries] == [
        True, *[False] * (len(entries) - 2), True]
    for entry in entries:
        assert "--compile" in entry["cmd"] and entry["basis"] in ("measured", "estimate")
        script = entry["cmd"][1]
        if script == "mgpu/hybrid.py":
            config = hybrid.parse_args(entry["cmd"][2:])
            assert config.L == 62 and config.reg == "shard"
            assert config.N == 62 * config.groups
            assert (config.frames, config.eval) == (
                (20, "skip") if entry["id"].startswith("HT-") else (50, "none"))
            assert entry["out"] == f"{config.seq}/{hybrid.output_name(config)}.json"
        elif script == "mgpu/bench/handoff_skip.py":
            config = handoff_skip.parse_args(entry["cmd"][2:])
            assert (config.N, config.L, config.frames, config.eval) == (
                500, 500 // gpus, 20, "skip")
            assert entry["out"] == f"{config.seq}/{handoff.output_name(config)}.json"
        elif script == "mgpu/dp.py":
            assert value(entry, "--reg") == "shard"


def test_load_and_profile_flags():
    head, *jobs, tail = matrix.plan("p0prof", 8)
    for load in (head, tail):
        assert load["gpus"] == 1 and value(load, "--eval") == "skip"
        assert value(load, "--frames") == "6" and value(load, "--steps") == "100"
    assert [entry["id"] for entry in jobs] == [
        f"T-p8-prof-{mode}-r{k}" for k in (1, 2) for mode in ("pf", "nopf")]
    for entry in jobs:
        assert "--profile" in entry["cmd"]
        assert ("--no-prefetch" in entry["cmd"]) is ("nopf" in entry["id"])
        assert (value(entry, "--frames"), value(entry, "--steps"), value(entry, "--eval")) == (
            "20", "62", "skip")


@pytest.mark.parametrize("name,gpus", [("p0", 1), ("p0", 4), ("p0", 8), ("p0prof", 8)])
def test_p0_estimates_fit_function_timeout(name, gpus):
    source = MODAL_APP.read_text()
    minutes = int(re.search(rf"^P0G{gpus}_TIMEOUT = (\d+) \* 60$", source, re.M)[1])
    assert minutes <= 40
    assert sum(entry["est_s"] for entry in matrix.plan(name, gpus)) <= minutes * 60 - 120


def test_modal_functions_request_80gb_and_never_skip_the_check():
    source = MODAL_APP.read_text()
    for gpus in (1, 4, 8):
        block = re.search(rf"@app\.function\((?:(?!@app\.function).)*?\)\ndef p0g{gpus}\(",
                          source, re.S)[0]
        for wanted in (f'gpu="A100-80GB:{gpus}"', "max_containers=1", "retries=0",
                       "min_containers=0", f"cpu={gpus} * CPU_PER_GPU",
                       f"memory={gpus} * MEMORY_MIB_PER_GPU"):
            assert wanted in block
    assert run_matrix.LOCAL_TEST_FLAG not in source
    assert "--local" not in source


def test_only_keeps_both_loads(tmp_path):
    _, entries = run_matrix.parse_args(
        ["--plan", "p0", "--gpus", "4", "--only", "HT-f2b2-r1", "--out", str(tmp_path)])
    assert [entry["id"] for entry in entries] == ["L-head", "HT-f2b2-r1", "L-tail"]
    with pytest.raises(SystemExit):
        run_matrix.parse_args(
            ["--plan", "p0", "--gpus", "4", "--only", "L-", "--out", str(tmp_path)])


def test_out_is_optional_only_for_dry_runs():
    argv = ["--plan", "p0", "--gpus", "8"]
    assert run_matrix.parse_args([*argv, "--dry-run"])[0].out == Path("OUT")
    with pytest.raises(SystemExit):
        run_matrix.parse_args(argv)


def test_mismatch_flag_requires_local(tmp_path):
    argv = ["--plan", "p0", "--gpus", "1", "--out", str(tmp_path), run_matrix.LOCAL_TEST_FLAG]
    with pytest.raises(SystemExit):
        run_matrix.parse_args(argv)
    assert run_matrix.parse_args([*argv, "--local"])[0].allow_gpu_mismatch


@pytest.mark.parametrize("listing,gpus,ok", [
    ("0, NVIDIA A100-SXM4-80GB, 81920", 1, True),
    ("0, NVIDIA A100 80GB PCIe, 81920\n1, NVIDIA A100-SXM4-80GB, 81920", 2, True),
    ("0, NVIDIA A100-SXM4-40GB, 40960", 1, False),
    ("0, NVIDIA A100-SXM4-80GB, 81920\n1, NVIDIA A100-SXM4-40GB, 40960", 1, False),
    ("0, NVIDIA H100 80GB HBM3, 81559", 1, False),
    ("0, NVIDIA GeForce RTX 5070 Ti, 16303", 1, False),
    ("0, NVIDIA A100-SXM4-80GB, 81920", 4, False),
    (None, 1, False),
])
def test_gpu_check(listing, gpus, ok):
    assert (run_matrix.gpu_problem(listing, gpus) is None) is ok


def test_wrong_gpu_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(run_matrix, "probe",
                        lambda *command: "0, NVIDIA A100-SXM4-40GB, 40960")
    monkeypatch.setattr(run_matrix, "run", lambda *args, **kwargs: pytest.fail("jobs started"))
    assert run_matrix.main(["--plan", "p0", "--gpus", "1", "--out", str(tmp_path)]) != 0
    row, = json.loads((tmp_path / "status.json").read_text())
    assert row["id"] == "gpu-check" and row["rc"] != 0 and "40GB" in row["error"]


def fake(job_id, load=False, estimate=1):
    script = ("from pathlib import Path; import sys; "
              f"(Path(sys.argv[-1]) / '{job_id}.json').write_text("
              "'{\"timing\": {\"ms_per_step\": 2.0}}')")
    entry = {"id": job_id, "cmd": [sys.executable, "-c", script], "est_s": estimate,
             "gpus": 1, "out": f"{job_id}.json"}
    return {**entry, "every_launch": True} if load else entry


@pytest.fixture
def no_probe(monkeypatch):
    monkeypatch.setattr(run_matrix, "environment", dict)
    monkeypatch.setattr(run_matrix, "probe", lambda *command: None)
    monkeypatch.setattr(run_matrix, "gpu_query", lambda *extra: [
        sys.executable, "-c", "print('0, t, 40, 100, 1410, 1593, 0x0', flush=True)"])


def rows(path):
    return [(row["id"], row["skipped"], row.get("reason"))
            for row in json.loads((path / "status.json").read_text())]


def test_loads_repeat_only_while_jobs_are_pending(tmp_path, no_probe):
    entries = [fake("L-head", True), fake("one"), fake("L-tail", True)]
    assert run_matrix.run(entries, tmp_path, "p0", 1) == 0
    assert rows(tmp_path) == [("L-head", False, None), ("one", False, None),
                              ("L-tail", False, None)]
    # A partial resume reruns both loads and keeps their history.
    assert run_matrix.run([*entries[:2], fake("two"), entries[2]], tmp_path, "p0", 1) == 0
    assert [row[:2] for row in rows(tmp_path)] == [
        ("L-head", False), ("one", True), ("two", False), ("L-tail", False)]
    history = [json.loads(line) for line in (tmp_path / "load.jsonl").read_text().splitlines()]
    assert [row["id"] for row in history] == ["L-head", "L-tail"] * 2
    assert all(row["ms_per_step"] == 2.0 for row in history)
    env = json.loads((tmp_path / "env.json").read_text())
    assert [row["id"] for row in env["load"]] == ["L-head", "L-tail"]
    assert env["cpu_cores_affinity"] > 0 and "gpu_state" in env
    # Nothing left to measure: nothing runs.
    assert run_matrix.run(entries, tmp_path, "p0", 1) == 0
    assert all(skipped for _, skipped, _ in rows(tmp_path))


def test_budget_stop_still_runs_the_tail_load(tmp_path, no_probe):
    entries = [fake("L-head", True), fake("one"), fake("large", estimate=500),
               fake("small"), fake("L-tail", True, estimate=30)]
    assert run_matrix.run(entries, tmp_path, "p0", 1, budget_s=200) == 0
    assert rows(tmp_path) == [
        ("L-head", False, None), ("one", False, None), ("large", True, "budget"),
        ("small", True, "budget"), ("L-tail", False, None)]


def test_rank_profile():
    segments = [{"image_fwd": 2.0, "allreduce": 1.0, "adam": 1.0},
                {"image_fwd": 1.0, "allreduce": 3.0, "adam": 1.0}]
    summary = run_matrix.rank_profile({"timing": {"segments_ms": {"per_rank": segments}}})
    assert [(row["compute_ms"], row["allreduce_ms"], row["allreduce_excess_ms"])
            for row in summary["ranks"]] == [(3.0, 1.0, 0.0), (2.0, 3.0, 2.0)]


class FakeSkipTrainer(handoff_skip.SkipFinish, FakeTrainer):
    pass


def test_handoff_skip_matches_eval_none_schedule(tmp_path):
    runs = {}
    for mode in ("none", "skip"):
        out = tmp_path / mode
        out.mkdir()
        config = config_for(out, workers=2, release=3, frames=4)
        config.eval = mode
        if mode == "none":
            path = handoff.launch(config, FakeTrainer)
        else:
            path = handoff_skip.launch(config, FakeSkipTrainer)
        events = [json.loads(line)
                  for line in path.with_suffix(".events.jsonl").read_text().splitlines()]
        order = {worker: [(row["ev"], row["frame"]) for row in events
                          if row["worker"] == worker and row["ev"] != "eval_end"]
                 for worker in range(2)}
        runs[mode] = json.loads(path.read_text()), order, path
    (plain, plain_order, _), (skipped, skip_order, path) = runs["none"], runs["skip"]
    assert skip_order == plain_order
    assert sum(ev == "handoff_sent" for rows_ in skip_order.values() for ev, _ in rows_) == 2
    assert sum(ev == "handoff_recv" for rows_ in skip_order.values() for ev, _ in rows_) == 2
    assert skipped["config"] == {**plain["config"], "eval": "skip"}
    assert [row["frame"] for row in skipped["per_frame"]] == [0, 1, 2, 3]
    assert all(set(row) <= {"frame", "seconds"} for row in skipped["per_frame"])
    assert not (path.parent / f"params_{path.stem}").exists()


@pytest.mark.parametrize("flags", [["--eval", "none"], ["--eval", "inline"]])
def test_handoff_skip_rejects_other_eval_modes(flags):
    with pytest.raises(SystemExit):
        handoff_skip.parse_args(["--seq", "tiny", "--N", "7", "--L", "3", *flags])
