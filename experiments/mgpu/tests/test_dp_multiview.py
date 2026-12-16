import json
import random
import sys
from math import ceil

import pytest
import torch

from experiments.g0 import g0
from experiments.mgpu import dp
from experiments.mgpu.bench import matrix


@pytest.mark.parametrize("ranks, views_per_rank", [(3, 1), (2, 3), (1, 8)])
def test_rank_views_partition_one_sample(monkeypatch, ranks, views_per_rank):
    cameras = list(range(12))
    batch = ranks * views_per_rank
    expected = random.Random(19).sample(cameras, batch)
    rng = random.Random()
    monkeypatch.setattr(dp, "random", rng)
    assigned = []
    for rank in range(ranks):
        rng.seed(19)
        block = dp.sample_rank_views(cameras, rank, ranks, views_per_rank)
        assert len(block) == views_per_rank
        assigned.extend(block)
    assert assigned == expected
    assert len(set(assigned)) == batch


@pytest.mark.parametrize("adam, suffix", [("none", ""), ("g", "g"), ("e", "e")])
def test_multiview_names_use_batch_and_record_layout(adam, suffix):
    sched, name = dp.schedule_and_filename(2, 62, "shard", True, adam, 8, "_test", views_per_rank=3)
    scaled = f"_adam{suffix}" if suffix else ""
    assert (sched, name) == (f"b6N62{suffix}", f"dp_b6N62_r2v3_shard_c{scaled}_8_test.json")
    assert g0.parse(sched)["batch"] == 6


@pytest.mark.parametrize("views", ["0", "-1"])
def test_cli_rejects_nonpositive_views(monkeypatch, capsys, views):
    monkeypatch.setattr(sys, "argv", ["dp.py", "--seq", "test", "--views-per-rank", views])
    with pytest.raises(SystemExit) as error:
        dp.main()
    assert error.value.code == 2
    assert "--views-per-rank must be positive" in capsys.readouterr().err


def test_load_rejects_batch_exceeding_training_cameras(monkeypatch, tmp_path):
    monkeypatch.setattr(g0, "DATA", tmp_path)
    monkeypatch.setattr(g0, "META", {}, raising=False)
    sequence = tmp_path / "test"
    sequence.mkdir()
    (sequence / "train_meta.json").write_text(json.dumps({"fn": [["a", "b", "c", "d"], ["a", "b"]]}))
    (sequence / "test_meta.json").write_text(json.dumps({"fn": [["e"], ["e"]]}))
    checkpoint = {"loaded": True}
    torch.save(checkpoint, sequence / "frame0.pt")

    assert dp.load_sequence("test", tmp_path, 0, frames=2, batch=2) == checkpoint
    with pytest.raises(ValueError, match=r"\(4\) exceeds the 2 training cameras in frame 1"):
        dp.load_sequence("test", tmp_path, 0, frames=2, batch=4)


@pytest.mark.parametrize("reg", ["replicate", "rank0", "shard"])
def test_multiview_backward_matches_single_average(reg):
    parameter = torch.tensor(0.75, requires_grad=True)
    cameras = [0.0, 0.25, 0.5, 1.25]
    events = []

    def track(loss, name):
        events.append((name, "forward"))
        loss.register_hook(lambda _: events.append((name, "backward")))
        return loss

    def image_loss(params, view, variables):
        return track((params - view).square(), view)

    def frame_reg():
        return track(parameter.square() * reg_weight, "reg")

    expected_events = []
    for rank in range(2):
        rank_views = cameras[rank * 2:rank * 2 + 2]
        reg_weight = rank / 2 + 0.25 if reg == "shard" else 1.0
        scale = 0.5 if reg == "replicate" else 1.0
        regularizer = None if reg == "rank0" and rank != 0 else frame_reg
        dp.backward_multiview(image_loss, parameter, {}, rank_views, len(cameras), regularizer, scale, None)
        for name in [*rank_views, *(["reg"] if regularizer is not None else [])]:
            expected_events.extend([(name, "forward"), (name, "backward")])

    average = (parameter - torch.tensor(cameras)).square().mean() + parameter.square()
    expected, = torch.autograd.grad(average, parameter)
    torch.testing.assert_close(parameter.grad, expected)
    assert events == expected_events


def test_full_matrix_includes_only_compiled_one_rank_multiview():
    entries = [entry for entry in matrix.plan("full", 1) if entry["id"].startswith("E-")]
    assert [entry["id"] for entry in entries] == ["E-p1-v2", "E-p1-v4", "E-p1-v8"]
    for entry, views in zip(entries, (2, 4, 8)):
        cmd = entry["cmd"]
        for flag, value in [("--ranks", "1"), ("--views-per-rank", str(views)),
                            ("--frames", "20"), ("--steps", "62"), ("--reg", "shard")]:
            assert cmd[cmd.index(flag) + 1] == value
        assert "--compile" in cmd
        assert entry["gpus"] == 1
        assert entry["out"] == f"basketball/dp_b{views}N62_r1v{views}_shard_c_20_E-p1-v{views}.json"
        assert entry["est_s"] == ceil(85 + 19 * (62 * 0.040 * views + 1))
