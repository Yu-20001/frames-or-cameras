import pytest
import torch
import torch.distributed as dist

from experiments.g0 import g0
from experiments.mgpu.dp import MASTER_ADDR, GradientBuffer, open_rendezvous, schedule_and_filename
from experiments.mgpu.losses import row_bounds


@pytest.mark.parametrize("ranks", [1, 2, 3, 8])
@pytest.mark.parametrize("rows", [0, 1, 7, 17, 24])
def test_row_partition_covers_each_row_once(rows, ranks):
    bounds = [row_bounds(rows, rank, ranks) for rank in range(ranks)]
    assert [row for start, end in bounds for row in range(start, end)] == list(range(rows))
    assert bounds[0][0] == 0 and bounds[-1][1] == rows
    sizes = [end - start for start, end in bounds]
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(
    "ranks, steps, reg, compiled, adam, tag, expected_sched, expected_name",
    [
        (2, 20, "replicate", False, "none", "", "b2N20", "dp_b2N20_replicate_4.json"),
        (3, 15, "rank0", False, "g", "_run", "b3N15g", "dp_b3N15_rank0_adamg_4_run.json"),
        (1, 9, "shard", True, "e", "_x", "b1N9e", "dp_b1N9_shard_c_adame_4_x.json"),
    ],
)
def test_names_match_simulation(ranks, steps, reg, compiled, adam, tag, expected_sched, expected_name):
    sched, filename = schedule_and_filename(ranks, steps, reg, compiled, adam, 4, tag)
    assert (sched, filename) == (expected_sched, expected_name)
    parsed = g0.parse(sched)
    assert (parsed["batch"], parsed["n_iter"], parsed["adam"]) == (ranks, steps, None if adam == "none" else adam)


def test_rendezvous_keeps_distinct_ports_open():
    first, second = open_rendezvous(), open_rendezvous()
    assert first.port > 0 and second.port > 0 and first.port != second.port
    for store in (first, second):
        client = dist.TCPStore(MASTER_ADDR, store.port)
        client.set("port", str(store.port))
        assert store.get("port") == str(store.port).encode()


def test_gradient_buffer_excludes_frozen_and_pads_missing_grads():
    trained = torch.nn.Parameter(torch.zeros(2, 2))
    missing = torch.nn.Parameter(torch.zeros(1))
    frozen = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.Adam([{"params": [trained, missing], "lr": 0.1},
                                  {"params": [frozen], "lr": 0.0}])
    trained.grad = torch.ones_like(trained)
    frozen.grad = torch.ones_like(frozen)
    buffer = GradientBuffer(optimizer)

    buffer.pack()
    torch.testing.assert_close(buffer.flat, torch.tensor([1., 1., 1., 1., 0.]))
    buffer.flat.add_(2)
    buffer.unpack()
    torch.testing.assert_close(trained.grad, torch.full_like(trained, 3))
    torch.testing.assert_close(missing.grad, torch.full_like(missing, 2))
    torch.testing.assert_close(frozen.grad, torch.ones_like(frozen))
