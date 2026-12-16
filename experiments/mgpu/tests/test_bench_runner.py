import json
from pathlib import Path
import sys
import tarfile

import pytest

from experiments.mgpu.bench import run_matrix


def fake(job_id, action, estimate=1):
    script = f"from pathlib import Path; import sys; out = Path(sys.argv[-1]); {action}"
    return {"id": job_id, "cmd": [sys.executable, "-c", script],
            "est_s": estimate, "gpus": 1, "out": f"{job_id}.json"}


@pytest.fixture(autouse=True)
def no_environment_probe(monkeypatch):
    monkeypatch.setattr(run_matrix, "environment", dict)


def test_skip_fail_continue_and_bundle(tmp_path):
    (tmp_path / "existing.json").write_text("{}")
    entries = [
        fake("existing", "raise RuntimeError('must be skipped')"),
        fake("failure", "raise SystemExit(7)"),
        fake("success", "(out / 'success.json').write_text('{}'); "
             "(out / 'success.events.jsonl').write_text('{}'); (out / 'params.npz').touch()"),
    ]
    checkpoints = []

    def checkpoint():
        checkpoints.append(json.loads((tmp_path / "status.json").read_text())[-1]["id"])

    assert run_matrix.run(entries, tmp_path, "smoke", 2, checkpoint=checkpoint) == 1
    rows = json.loads((tmp_path / "status.json").read_text())
    assert [(row["id"], row["rc"], row["skipped"]) for row in rows] == [
        ("existing", 0, True), ("failure", 7, False), ("success", 0, False),
    ]
    assert checkpoints == ["failure", "success"]
    with tarfile.open(tmp_path / "results_smoke_2gpu.tar.gz") as bundle:
        assert set(bundle.getnames()) == {
            "env.json", "status.json", "existing.json", "success.json", "success.events.jsonl",
            "logs/failure.log", "logs/success.log",
        }


def test_budget_records_unstarted_jobs(tmp_path, capsys):
    entries = [fake("one", "raise SystemExit(7)"), fake("two", "raise SystemExit(8)")]
    assert run_matrix.run(entries, tmp_path, "smoke", 2, budget_s=0) == 0
    assert "BUDGET_STOP before one" in capsys.readouterr().out
    rows = json.loads((tmp_path / "status.json").read_text())
    assert [(row["id"], row["rc"], row["reason"]) for row in rows] == [
        ("one", None, "budget"), ("two", None, "budget"),
    ]
    assert not list((tmp_path / "logs").iterdir())


def test_budget_stop_preserves_prior_failure(tmp_path, capsys):
    entries = [fake("failure", "raise SystemExit(7)"),
               fake("later", "raise SystemExit(8)", estimate=200)]
    assert run_matrix.run(entries, tmp_path, "smoke", 2, budget_s=100) == 1
    assert "BUDGET_STOP before later" in capsys.readouterr().out
    rows = json.loads((tmp_path / "status.json").read_text())
    assert [(row["id"], row["rc"]) for row in rows] == [("failure", 7), ("later", None)]


def test_timeout_kills_child_process_group(tmp_path):
    pid_file = tmp_path / "grandchild"
    command = [
        sys.executable, "-c",
        "import subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(30)",
        str(pid_file),
    ]
    log = tmp_path / "timeout.log"
    assert run_matrix.run_command(command, log, timeout=1) == 124
    assert "TIMEOUT" in log.read_text()
    stat = Path("/proc") / pid_file.read_text() / "stat"
    # The kernel may briefly retain a zombie until its new parent reaps it.
    try:
        state = stat.read_text().split(") ", 1)[1].split()[0]
    except FileNotFoundError:
        pass
    else:
        assert state == "Z"


def test_launch_limit_persists_and_is_per_name(tmp_path):
    main = tmp_path / "bench8-main.json"
    trial = tmp_path / "bench8-trial.json"
    assert run_matrix.record_launch(main, limit=2) == (1, True)
    assert run_matrix.record_launch(main, limit=2) == (2, True)
    assert run_matrix.record_launch(main, limit=2) == (3, False)
    assert json.loads(main.read_text()) == {"attempts": 3, "limit": 2}
    assert run_matrix.record_launch(trial, limit=2) == (1, True)


def test_nondefault_sequence_checkpoint_and_artifacts(tmp_path, monkeypatch):
    experiments = tmp_path / "experiments"
    source = experiments / "g0" / "out" / "juggle" / "frame0.pt"
    source.parent.mkdir(parents=True)
    source.touch()
    monkeypatch.setattr(run_matrix, "EXPERIMENTS", experiments)
    out = tmp_path / "out"
    seq_dir = out / "juggle"
    assert run_matrix.main([
        "--plan", "second", "--seq", "juggle", "--gpus", "8", "--gpu-counts", "8",
        "--budget-s", "0", "--out", str(out),
    ]) == 0
    assert (seq_dir / "frame0.pt").resolve() == source
    assert sorted(path.name for path in out.iterdir()) == ["juggle"]
    rows = json.loads((seq_dir / "status.json").read_text())
    assert [row["id"] for row in rows] == ["B-p8", "C-w8-L62", "T-p8",
                                          "H-f2b4", "H-f4b2", "HT-f2b4", "HT-f4b2"]
    assert all(row["reason"] == "budget" for row in rows)
    with tarfile.open(seq_dir / "results_second_8gpu.tar.gz") as bundle:
        assert set(bundle.getnames()) == {"env.json", "status.json"}

    assert run_matrix.main([
        "--plan", "second", "--gpus", "8", "--gpu-counts", "8",
        "--budget-s", "0", "--out", str(out),
    ]) == 0
    with tarfile.open(out / "results_second_8gpu.tar.gz") as bundle:
        assert set(bundle.getnames()) == {"env.json", "status.json"}
