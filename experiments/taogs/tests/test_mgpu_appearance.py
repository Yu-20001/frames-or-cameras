"""CPU tests of mgpu_appearance.py. Run with the TaoGS venv:
PYTHONDONTWRITEBYTECODE=1 third_party/TaoGS/.venv/bin/python -m pytest tests -p no:cacheprovider
"""
import ast
import json
import random
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.dont_write_bytecode = True  # nothing may be written into the pinned copy
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import mgpu_appearance as mgpu  # noqa: E402

TAOGS = mgpu.taogs_root()
sys.path.insert(1, str(TAOGS))


# ---- camera draws -------------------------------------------------------------------------------------------
def cam_appearance_draw():
    """The camera-picking loop of cam_appearance.py, taken from its source."""
    source = (HERE / "cam_appearance.py").read_text()
    block = source.split("NEW_BLOCK = '''\\\n", 1)[1].split("            # Render\n", 1)[0]
    loop = "        for _ in range(CAM_B):\n" + block.split("        for _ in range(CAM_B):\n", 1)[1]
    code = compile(textwrap.dedent(loop), "cam_appearance-pick", "exec")

    def draw(stack, cameras, count, randint):
        names = dict(viewpoint_stack=stack, picked=[], CAM_B=count, randint=randint,
                     scene=SimpleNamespace(getTrainCameras=lambda: cameras))
        exec(code, names)
        return names["picked"], names["viewpoint_stack"]

    return draw


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_every_rank_draws_the_same_distinct_cameras(count):
    cameras = [SimpleNamespace(image_name=str(i)) for i in range(77)]
    per_rank = []
    for _ in range(count):  # one process per rank, each seeded as safe_state does
        rng, stack, steps = random.Random(0), None, []
        for _ in range(200):
            picked, stack = mgpu.pick_cameras(stack, cameras.copy, count, rng.randint)
            steps.append([c.image_name for c in picked])
        per_rank.append(steps)
    assert all(steps == per_rank[0] for steps in per_rank)
    assert all(len(set(step)) == count for step in per_rank[0])
    # the ranks render different cameras in every step
    assert all(len({per_rank[r][s][r] for r in range(count)}) == count for s in range(200))


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_draws_equal_cam_appearance(count):
    cameras = [SimpleNamespace(image_name=str(i)) for i in range(77)]
    reference = cam_appearance_draw()
    mine, theirs = random.Random(3), random.Random(3)
    stack_mine = stack_theirs = None
    for _ in range(300):
        a, stack_mine = mgpu.pick_cameras(stack_mine, cameras.copy, count, mine.randint)
        b, stack_theirs = reference(stack_theirs, cameras, count, theirs.randint)
        assert [c.image_name for c in a] == [c.image_name for c in b]


# ---- regulariser shards -------------------------------------------------------------------------------------
def make_state(points=101, old=80, neighbours=9, seed=0):
    from utils.calc_utils import quaternion_inverse
    from utils.graph_utils import node_graph

    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, dtype=torch.float64) * scale).requires_grad_(True)

    xyz, rotation = rand(points, 3), rand(points, 4)
    scaling = (torch.randn(points, 3, generator=gen, dtype=torch.float64) * 2 - 4).requires_grad_(True)
    dc, rest, opacity = rand(points, 1, 3), rand(points, 15, 3), rand(points, 1)

    class Gaussians:
        last_frame_points = old
        rotation_activation = staticmethod(torch.nn.functional.normalize)
        get_xyz = property(lambda self: xyz)
        get_rotation_ori = property(lambda self: rotation)
        get_rotation = property(lambda self: torch.nn.functional.normalize(rotation))
        get_scaling_ori = property(lambda self: scaling)
        get_scaling = property(lambda self: torch.exp(scaling))
        get_features_dc = property(lambda self: dc)
        get_features_rest = property(lambda self: rest)
        get_opacity_ori = property(lambda self: opacity)

    graph = node_graph()
    with torch.no_grad():
        graph.indices_ = torch.randint(0, points, (points, neighbours), generator=gen)
        weights = torch.rand(points, neighbours, 1, generator=gen, dtype=torch.float64)
        graph.graph_weights_ = weights / weights.sum(1, keepdim=True)
        graph.pre_rotations_inv = quaternion_inverse(torch.nn.functional.normalize(rand(points, 4)))
        graph.prev_diff = rand(points, neighbours, 3).detach()
        for name, value in (("dc", dc), ("rest", rest), ("scaling", scaling), ("opacity", opacity)):
            setattr(graph, "regular_features_" + name if name in ("dc", "rest") else "regular_" + name,
                    (value[:old] + rand(*value[:old].shape, scale=0.1)).detach())
    return graph, Gaussians(), [xyz, rotation, scaling, dc, rest, opacity]


@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 8])
def test_shards_add_up_to_the_full_regulariser(ranks):
    from arguments import LossParamsS2

    graph, gaussians, params = make_state()
    lossp = LossParamsS2()
    full, info = graph.compute_loss(gaussians, lossp, False)
    assert set(info) == {"scaling", "rigid", "reg_pos", "reg_col"}
    assert all(abs(value) > 0 for value in info.values())
    full_grads = torch.autograd.grad(full, params, allow_unused=True)
    total, sums, grad_sum = 0.0, dict.fromkeys(info, 0.0), [torch.zeros_like(p) for p in params]
    for rank in range(ranks):
        share, share_info = mgpu.regularizer_shard(graph, gaussians, lossp, rank, ranks)
        total += share.item()
        for key, value in share_info.items():
            sums[key] += value
        for acc, grad in zip(grad_sum, torch.autograd.grad(share, params, allow_unused=True)):
            if grad is not None:
                acc += grad
    assert total == pytest.approx(full.item(), rel=1e-12)
    for key in info:
        assert sums[key] == pytest.approx(info[key], rel=1e-12)
    for a, b in zip(grad_sum, full_grads):
        b = torch.zeros_like(a) if b is None else b
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-14)


def test_shard_rows_partition():
    for total in (1, 7, 180846):
        for ranks in (1, 2, 3, 8):
            rows = [i for r in range(ranks) for i in range(total)[mgpu.shard_rows(total, r, ranks)]]
            assert rows == list(range(total))


def test_shard_refuses_terms_it_does_not_split():
    from arguments import LossParamsS2

    graph, gaussians, _ = make_state()
    lossp = LossParamsS2()
    lossp.repulsion_term = True
    with pytest.raises(AssertionError):
        mgpu.regularizer_shard(graph, gaussians, lossp, 0, 2)


# ---- source patch -------------------------------------------------------------------------------------------
def training_source():
    text = (TAOGS / "train.py").read_text()
    node = next(n for n in ast.parse(text).body if getattr(n, "name", "") == "training_appearance")
    return "".join(text.splitlines(True)[node.lineno - 1:node.end_lineno])


def test_patch_applies_to_the_pinned_train():
    patched = mgpu.patch_source(training_source())
    compile(patched, "patched", "exec")
    assert patched.count("MGPU.sync_gradients(appearance_gaussian)") == 1
    assert patched.index("loss.backward()") < patched.index("MGPU.sync_gradients") \
        < patched.index("appearance_gaussian.optimizer.step()")
    assert patched.count("appearance_gaussian.optimizer.step()") == 1
    assert patched.count("loss.backward()") == 1


def test_patch_rejects_changed_source():
    with pytest.raises(AssertionError):
        mgpu.patch_source(training_source().replace("loss.backward()", "loss.backward(retain_graph=True)  "
                                                    ).replace("# Pick a random Camera", "# Pick"))


# ---- result json --------------------------------------------------------------------------------------------
def record(frame, seconds, diff=0.0, segments=True):
    value = dict(frame=frame, seconds=seconds, rebuild_seconds=1.0, train_seconds=seconds - 1, load_s=0.5,
                 loop_seconds=seconds - 2, ms_per_step=seconds, replica_max_diff=diff)
    if segments:
        rows = [{s: float(frame + r) for s in mgpu.SEGMENTS} for r in range(2)]
        value["segments_ms"] = dict(per_rank=rows, max=rows[1])
    return value


def test_result_format_and_resume():
    config = dict(ranks=2, steps=625)
    first = mgpu.build_result(config, [record(1, 10.0)], 4)
    assert (first["frames_done"], first["complete"], first["sched"]) == (2, False, "b2N625")
    merged = mgpu.merge_frames(first["per_frame"], [record(3, 14.0, 0.25), record(2, 12.0)])
    result = json.loads(json.dumps(mgpu.build_result(config, merged, 4)))
    assert [f["frame"] for f in result["per_frame"]] == [1, 2, 3]
    assert result["complete"] and result["frames_done"] == 4
    assert result["timing"]["seconds"] == pytest.approx(12.0)
    assert result["timing"]["load_s"] == pytest.approx(0.5)
    assert result["timing"]["replica_max_diff"] == 0.25
    assert set(result["timing"]["segments_ms"]["max"]) == set(mgpu.SEGMENTS)
    assert result["timing"]["segments_ms"]["per_rank"][1]["render"] == pytest.approx(3.0)


def test_result_without_profile():
    result = mgpu.build_result(dict(ranks=1, steps=8), [record(1, 3.0, segments=False)], 2)
    assert "segments_ms" not in result["timing"] and result["complete"]


# ---- GPU assignment -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("visible,devices", [(None, [0, 1, 2, 3]), ("4,5,6,7", [0, 1, 2, 3]),
                                             ("GPU-a,GPU-b", [1, 0])])
def test_each_rank_gets_its_own_gpu_first_and_sees_all(visible, devices):
    orders = [mgpu.visible_order(visible, devices, rank).split(",") for rank in range(len(devices))]
    assert len({order[0] for order in orders}) == len(devices)
    assert all(sorted(order) == sorted(orders[0]) for order in orders)
    names = visible.split(",") if visible else None
    assert [order[0] for order in orders] == [names[d] if names else str(d) for d in devices]


def test_local_ranks_on_one_gpu():
    assert [mgpu.visible_order(None, [0, 0], rank) for rank in (0, 1)] == ["0", "0"]


def test_guessing_the_device_from_the_rank_would_share_a_gpu():
    """The failed smoke run: with per-rank orders, cuda:<rank> is physical GPU 0 for both ranks."""
    orders = [mgpu.visible_order(None, [0, 1], rank).split(",") for rank in (0, 1)]
    assert [orders[rank][rank] for rank in (0, 1)] == ["0", "0"]
    assert [orders[rank][0] for rank in (0, 1)] == ["0", "1"]


def identity(uuid, bus):
    return dict(uuid=uuid, pci_bus_id=bus)


def test_duplicate_gpus():
    assert mgpu.duplicate_gpus([identity("a", "1"), identity("b", "2")]) == []
    assert mgpu.duplicate_gpus([identity("a", "1"), identity("b", "2"), identity("a", "1")]) == [[0, 2]]
    assert mgpu.duplicate_gpus([identity("a", "1"), identity("b", "1")]) == [[0, 1]]  # bus id decides
    assert mgpu.duplicate_gpus([identity("a", None), identity("a", "2")]) == [[0, 1]]  # fall back to UUID
    assert mgpu.duplicate_gpus([identity("a", None), identity("b", None)]) == []


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_shared_gpu_is_fatal_only_for_nccl(backend):
    store = torch.distributed.HashStore()
    other = dict(identity("a", "1"), visible="0")
    store.set("gpu/1", json.dumps(other))
    store.set("gpu_checked/1", "1")
    call = lambda: mgpu.check_distinct_gpus(store, 0, 2, identity("a", "1"), backend, "0")
    if backend == "nccl":
        with pytest.raises(RuntimeError, match=r"ranks \[\[0, 1\]\] share a physical GPU"):
            call()
    else:
        call()


# ---- arguments ----------------------------------------------------------------------------------------------
def test_arguments():
    common = ["--base", "b", "--prepared", "p", "--out", "o", "--frames", "4", "--n", "625"]
    local = mgpu.parse_args(["--ranks", "2", "--devices", "0,0", *common])
    assert (local.backend, local.reg, local.devices) == ("gloo", "replicate", [0, 0])
    cloud = mgpu.parse_args(["--ranks", "8", *common])
    assert cloud.backend == "nccl" and cloud.devices == list(range(8))
    with pytest.raises(SystemExit):
        mgpu.parse_args(["--ranks", "2", "--devices", "0", *common])
