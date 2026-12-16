import json
from unittest.mock import patch

import pytest
import torch.multiprocessing as mp

from experiments.mgpu.bench import matrix, run_matrix
from experiments.mgpu.handoff import launch, output_name, parse_args, timing_summary
from experiments.mgpu.tests.test_handoff import WarmupTrainer, config_for


class SequentialTrainer(WarmupTrainer):
    def warmup(self, rank, mailboxes):
        assert not mailboxes
        super().warmup(rank, mailboxes)

    def upload_packet(self, packet):
        raise AssertionError("sequential packet should already be on the trainer device")


def test_sequential_worker_keeps_state_local(tmp_path):
    baseline = config_for(tmp_path, workers=1, release=7)
    handoff = json.loads(launch(baseline, WarmupTrainer).read_text())
    config = parse_args(["--seq", "tiny", "--N", "7", "--L", "7", "--frames", "6",
                         "--sequential", "--out", str(tmp_path)])
    with patch.object(mp.get_context("spawn"), "Queue", side_effect=AssertionError("mailbox")):
        path = launch(config, SequentialTrainer)

    assert path.name == "seq_N7_w1_6.json"
    result = json.loads(path.read_text())
    assert result["sched"] == "seqn7"
    assert result["config"]["sequential"] is True
    assert handoff["config"]["sequential"] is False
    assert result["timing"]["handoff_ms"] is None
    assert result["timing"]["handoff_bytes"] == 0
    assert 0 < result["timing"]["warmup_s"] <= result["timing"]["startup_s"]
    events = [json.loads(line) for line in path.with_suffix(".events.jsonl").read_text().splitlines()]
    assert [event["ev"] for event in events] == ["frame_start", "frame_end", "eval_end"] * 5
    assert len(result["per_frame"]) == len(handoff["per_frame"]) == config.frames
    for row, expected in zip(result["per_frame"], handoff["per_frame"]):
        assert {key: value for key, value in row.items() if key != "seconds"} == {
            key: value for key, value in expected.items() if key != "seconds"
        }


@pytest.mark.parametrize("workers,release", [(2, 7), (1, 6), (1, 8)])
def test_sequential_rejects_invalid_workers_or_release(workers, release, capsys):
    with pytest.raises(SystemExit) as error:
        parse_args(["--seq", "tiny", "--N", "7", "--L", str(release), "--workers",
                    str(workers), "--devices", ",".join(["0"] * workers), "--sequential"])
    assert error.value.code == 2
    assert "--sequential requires --workers 1 and --L equal to --N" in capsys.readouterr().err


def test_frame_interval_median_discards_first_interval_per_worker(tmp_path):
    config = config_for(tmp_path)
    events = [dict(ev="frame_end", worker=worker, time=time, train_ms=1)
              for worker, times in enumerate(((113, 1, 105, 101), (64, 58, 2)))
              for time in times]
    timing = timing_summary(events, config, startup_s=1)
    assert timing["frame_interval_median_s"] == 3
    assert timing["frame_interval_s"] == (101 - 58) / 2
    warmup_only = [row for row in events if row["time"] in (1, 101, 2, 58)]
    assert timing_summary(warmup_only, config, startup_s=1)["frame_interval_median_s"] is None


@pytest.mark.parametrize("name,gpus,expected", [
    ("full", 8, {
        "C-seq-n500": (1, 20, 500, 500, "none"),
        "C-seq-n250": (1, 20, 250, 250, "none"),
        "C-seq-n125": (1, 50, 125, 125, "none"),
        "C-w2-L250": (2, 50, 500, 250, "none"),
        "C-w4-L125": (4, 50, 500, 125, "none"),
        "C-w4-L125-eager": (4, 50, 500, 125, "none"),
        "C-w8-L62": (8, 50, 500, 62, "none"),
        "C-w8-inline": (8, 50, 500, 62, "inline"),
    }),
    ("h100", 2, {
        "h100-seq-n500": (1, 8, 500, 500, "none"),
        "h100-handoff-w2": (2, 8, 500, 250, "none"),
    }),
])
def test_handoff_matrix_ids_and_commands(name, gpus, expected):
    entries = {entry["id"]: entry for entry in matrix.plan(name, gpus)
               if entry["cmd"][1] == "mgpu/handoff.py"}
    assert entries.keys() == expected.keys()
    for job_id, (workers, frames, steps, release, evaluation) in expected.items():
        entry = entries[job_id]
        config = parse_args(entry["cmd"][2:])
        assert (config.workers, config.frames, config.N, config.L, config.eval) == (
            workers, frames, steps, release, evaluation
        )
        assert config.sequential == (workers == 1)
        assert entry["out"] == f"{config.seq}/{output_name(config)}.json"
        if config.sequential:
            capped = run_matrix.prepare(entry, local=True, frames_cap=4)
            assert capped["out"] == f"{config.seq}/seq_N{steps}_w1_c_4_{job_id}.json"
