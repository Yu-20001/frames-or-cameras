from collections import Counter
import hashlib
import json
import re
import subprocess
import sys

import pytest

from experiments.mgpu.bench import matrix, run_matrix


@pytest.mark.parametrize("name", matrix.PLANS)
@pytest.mark.parametrize("gpus", [1, 2, 3, 4, 8])
def test_matrix_limits_and_unique_paths(name, gpus):
    entries = matrix.plan(name, gpus)
    assert len(entries) == len({entry["id"] for entry in entries})
    assert len(entries) == len({entry["out"] for entry in entries})
    for entry in entries:
        cmd = entry["cmd"]
        if cmd[1] == "mgpu/hybrid.py":
            groups = int(cmd[cmd.index("--groups") + 1])
            batch = int(cmd[cmd.index("--ranks-per-group") + 1])
            assert groups * batch == entry["gpus"]
        else:
            count_flag = "--ranks" if "--ranks" in cmd else "--workers"
            assert int(cmd[cmd.index(count_flag) + 1]) == entry["gpus"]
        assert entry["gpus"] in {n for n in matrix.GPU_COUNTS if n <= gpus}
        assert re.fullmatch(r"[A-Za-z0-9_-]+", entry["id"])
        assert entry["est_s"] > 0


def test_full_groups_and_partition(tmp_path):
    full = matrix.plan("full", 8)
    assert Counter(entry["id"].split("-")[0] for entry in full) == {
        "A": 18, "B": 5, "C": 8, "D": 2, "E": 3, "T": 4, "H": 2, "HT": 2,
    }
    assert [entry["gpus"] for entry in full] == sorted(entry["gpus"] for entry in full)
    parts = []
    for gpus, counts in [(2, "1,2"), (4, "4"), (8, "8")]:
        _, entries = run_matrix.parse_args(
            ["--plan", "full", "--gpus", str(gpus), "--gpu-counts", counts, "--out", str(tmp_path)]
        )
        assert {entry["gpus"] for entry in entries} == {int(count) for count in counts.split(",")}
        parts.extend(entry["id"] for entry in entries)
    assert parts == [entry["id"] for entry in full]


@pytest.mark.parametrize("counts", ["", "0", "1,", "one"])
def test_invalid_gpu_counts(tmp_path, counts):
    with pytest.raises(SystemExit) as error:
        run_matrix.parse_args(
            ["--plan", "full", "--gpus", "8", "--gpu-counts", counts, "--out", str(tmp_path)]
        )
    assert error.value.code == 2


def test_calibration_uses_one_compiled_rank():
    entry, = matrix.plan("calib", 8)
    cmd = entry["cmd"]
    assert entry["gpus"] == 1
    for flag, value in [("--ranks", "1"), ("--reg", "shard"), ("--steps", "62"), ("--frames", "13")]:
        assert cmd[cmd.index(flag) + 1] == value
    assert "--compile" in cmd
    assert "--profile" not in cmd


def test_a100_smoke_estimates_cover_measurements_within_budget():
    measured_and_previous = {
        "smoke-dp-profile": (87.4, 65),
        "smoke-dp-single": (11.0, 17),
        "smoke-handoff": (24.0, 28),
    }
    for job in matrix.plan("smoke", 2):
        measured, previous = measured_and_previous[job["id"]]
        assert measured <= job["est_s"] <= previous * 1.4


def test_dry_run_charges_all_container_gpus(tmp_path):
    out = tmp_path / "dry"
    result = subprocess.run(
        [sys.executable, run_matrix.__file__, "--plan", "full", "--gpus", "8",
         "--gpu-counts", "2", "--dry-run", "--out", str(out)],
        capture_output=True, text=True, check=True,
    )
    *jobs, total = result.stdout.splitlines()
    seconds = sum(int(re.search(r"\best_s=(\d+)", line)[1]) for line in jobs)
    assert jobs and all("gpus=2" in line for line in jobs)
    assert total == f"TOTAL est_s={seconds} minutes={seconds / 60:.3f} GPU hours={seconds * 8 / 3600:.3f}"
    assert not out.exists()


def test_local_flags_and_capped_result():
    dp, handoff, _ = matrix.plan("smoke", 2)
    dp = run_matrix.prepare(dp, local=True, frames_cap=3)
    handoff = run_matrix.prepare(handoff, local=True, frames_cap=3)
    assert dp["cmd"][dp["cmd"].index("--backend") + 1] == "gloo"
    assert "--backend" not in handoff["cmd"]
    for entry in (dp, handoff):
        assert entry["cmd"][entry["cmd"].index("--devices") + 1] == "0,0"
        assert entry["cmd"][entry["cmd"].index("--frames") + 1] == "3"
        assert entry["out"].endswith(f"_3_{entry['id']}.json")


def test_legacy_default_plan_snapshot():
    # Captured from matrix.plan before adding sequence selection and the new plans.
    # T, H and HT were added later; original jobs must stay byte-identical.
    snapshot = {name: [[entry for entry in matrix.plan(name, count)
                        if not entry["id"].startswith(("T-", "H-", "HT-"))]
                       for count in range(1, 9)]
                for name in ("smoke", "full", "calib", "h100")}
    encoded = json.dumps(snapshot, sort_keys=True).encode()
    assert hashlib.sha256(encoded).hexdigest() == (
        "ba097acc60bb355bd660f7463ea83f55bb81eb66065edc66a1830f1586aa8ff1"
    )


@pytest.mark.parametrize("seq", ["basketball", "football", "juggle", "tennis"])
def test_sequence_paths_and_calibration(tmp_path, seq):
    args, (entry,) = run_matrix.parse_args(
        ["--plan", "calib", "--gpus", "8", "--seq", seq, "--out", str(tmp_path)]
    )
    assert args.seq == seq
    job_id = "calib-p1" if seq == "basketball" else f"calib-p1-{seq}"
    assert entry["id"] == job_id
    assert entry["cmd"][entry["cmd"].index("--seq") + 1] == seq
    assert entry["cmd"][-2:] == ["--tag", f"_{job_id}"]
    frames = entry["cmd"][entry["cmd"].index("--frames") + 1]
    assert entry["out"] == f"{seq}/dp_b1N62_shard_c_{frames}_{job_id}.json"


def test_second_plan_is_subset_of_full():
    expected = {
        "D-p1-n62", "B-p1", "B-p2", "B-p4", "B-p8", "E-p1-v2", "E-p1-v4", "E-p1-v8",
        "C-seq-n250", "C-w2-L250", "C-w4-L125", "C-w8-L62",
        "T-p1", "T-p2", "T-p4", "T-p8",
        "H-f2b4", "H-f4b2", "HT-f2b4", "HT-f4b2",
    }
    full = {entry["id"]: entry for entry in matrix.plan("full", 8, "juggle")}
    second = matrix.plan("second", 8, "juggle")
    assert {entry["id"] for entry in second} == expected
    assert all(entry == full[entry["id"]] for entry in second)


def test_repeat_plan_adds_seeds_to_full_jobs():
    expected = {f"B-p{count}-s{seed}" for count in (1, 2, 4, 8) for seed in (2, 3)}
    expected.update(("C-w4-L125-s2", "C-w8-L62-s2"))
    full = {entry["id"]: entry for entry in matrix.plan("full", 8)}
    repeat = matrix.plan("repeat", 8)
    assert {entry["id"] for entry in repeat} == expected
    for entry in repeat:
        base, seed = entry["id"].rsplit("-s", 1)
        cmd = entry["cmd"].copy()
        index = cmd.index("--seed")
        assert cmd[index + 1] == seed
        del cmd[index:index + 2]
        assert cmd[-1] == f"_{entry['id']}"
        cmd[-1] = f"_{base}"
        assert cmd == full[base]["cmd"]
        assert entry["out"] == full[base]["out"].removesuffix(".json") + f"-s{seed}.json"


@pytest.mark.parametrize("name, expected", [
    ("second", ["B-p2", "C-w2-L250", "T-p2", "B-p8", "C-w8-L62", "T-p8",
                "H-f2b4", "H-f4b2", "HT-f2b4", "HT-f4b2"]),
    ("repeat", ["B-p2-s2", "B-p2-s3", "B-p8-s2", "B-p8-s3", "C-w8-L62-s2"]),
])
def test_new_plan_gpu_counts(tmp_path, name, expected):
    _, entries = run_matrix.parse_args(
        ["--plan", name, "--seq", "juggle", "--gpus", "8", "--gpu-counts", "2,8",
         "--out", str(tmp_path)]
    )
    assert [entry["id"] for entry in entries] == expected
    assert {entry["gpus"] for entry in entries} == {2, 8}


def test_timing_jobs_skip_evaluation_and_match_the_b_setup():
    full = {entry["id"]: entry for entry in matrix.plan("full", 8)}
    for count in (1, 2, 4, 8):
        entry = full[f"T-p{count}"]
        cmd = entry["cmd"]
        assert cmd[cmd.index("--eval") + 1] == "skip"
        assert cmd[cmd.index("--frames") + 1] == "20"
        assert cmd[cmd.index("--steps") + 1] == "62" and "--compile" in cmd
        assert cmd[cmd.index("--reg") + 1] == "shard" and entry["gpus"] == count
        assert entry["out"] == f"basketball/dp_b{count}N62_shard_c_20_T-p{count}.json"
        assert "--eval" not in full[f"B-p{count}"]["cmd"]
