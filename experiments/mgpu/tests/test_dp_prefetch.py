import threading
import time

import numpy as np
import pytest
import torch

from experiments.mgpu import dp


def test_prefetched_frames_match_synchronous_loading():
    calls = []

    def decode(frame):
        calls.append((frame, threading.current_thread() is not threading.main_thread()))
        return torch.full((2, 3), float(frame))

    loader = dp.ViewPrefetcher(decode, lambda frame, decoded: {"id": frame, "im": decoded * 2})
    loader.submit(1)
    loader.submit(1)  # a repeated submit must not decode twice
    loader.submit(2)
    for frame in (1, 2, 3):  # frame 3 was never submitted: decoded synchronously
        views = loader.get(frame)
        assert views["id"] == frame and torch.equal(views["im"], torch.full((2, 3), 2.0 * frame))
    loader.close()
    assert sorted(calls) == [(1, True), (2, True), (3, False)]
    load, wait, upload, decode_s, exchange = loader.averages()
    assert load >= wait >= 0 and upload >= 0 and decode_s >= 0


def test_prefetch_leaves_global_rng_untouched():
    import random

    py_state, torch_state = random.getstate(), torch.random.get_rng_state()
    np_state = np.random.get_state()[1].copy()
    loader = dp.ViewPrefetcher(lambda frame: torch.from_numpy(np.ones((4, 4), np.uint8)),
                               lambda frame, decoded: decoded)
    loader.submit(1)
    loader.get(1)
    loader.close()
    assert random.getstate() == py_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert (np.random.get_state()[1] == np_state).all()


def test_decode_failure_is_raised_not_hung():
    def decode(frame):
        raise OSError(f"missing image for frame {frame}")

    loader = dp.ViewPrefetcher(decode, lambda frame, decoded: decoded)
    loader.submit(1)
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(pytest.raises(OSError, loader.get, 1)))
    thread.start()
    thread.join(10)
    assert not thread.is_alive() and outcome
    loader.close()


def test_no_prefetch_loads_in_caller_thread():
    seen = []
    loader = dp.ViewPrefetcher(None, lambda frame, _: seen.append(threading.current_thread()) or frame,
                               enabled=False)
    loader.submit(1)
    assert loader.get(1) == 1 and seen == [threading.current_thread()]
    assert loader.averages()[3] == 0.0


def test_frame_intervals_exclude_evaluation():
    ends = [10.0, 14.0, 18.5, 23.0]
    evals = [1.5, 0.5, 0.0, 0.0]
    assert dp.frame_intervals(ends, evals) == pytest.approx([2.5, 4.0, 4.5])


def test_save_params_writes_named_npz(tmp_path):
    params = {"means3D": torch.zeros(3, 3), "unnorm_rotations": torch.ones(3, 4),
              "rgb_colors": torch.full((3, 3), 0.5), "other": torch.zeros(1)}
    dp.save_params(tmp_path / "params_x", 7, params)
    with np.load(tmp_path / "params_x" / "0007.npz") as saved:
        assert sorted(saved.files) == ["means3D", "rgb_colors", "unnorm_rotations"]
        assert saved["unnorm_rotations"].shape == (3, 4)


@pytest.mark.parametrize("flags, prefetch, eval_mode", [
    ([], True, "inline"), (["--no-prefetch"], False, "inline"), (["--eval", "none"], True, "none"), (["--eval", "skip"], True, "skip")])
def test_cli_flags(tmp_path, monkeypatch, flags, prefetch, eval_mode):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "frame0.pt").write_bytes(b"")
    seen = {}
    monkeypatch.setattr(dp.mp, "spawn", lambda fn, args, nprocs, join: seen.update(args=args[0]))
    monkeypatch.setattr("sys.argv", ["dp", "--seq", "s", "--out", str(tmp_path), *flags])
    dp.main()
    assert seen["args"].prefetch is prefetch and seen["args"].eval == eval_mode


# --- sharded decoding and exchange (CPU, gloo) ---------------------------------

import os  # noqa: E402

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

COUNT, HEIGHT, WIDTH = 5, 4, 6


def cameras():
    generator = torch.Generator().manual_seed(3)
    rgb = torch.randint(0, 256, (COUNT, HEIGHT, WIDTH, 3), dtype=torch.uint8, generator=generator)
    seg = torch.randint(0, 2, (COUNT, HEIGHT, WIDTH), dtype=torch.uint8, generator=generator)
    return rgb, seg


def exchange_worker(rank, ranks, port, scenario):
    store = dist.TCPStore(dp.MASTER_ADDR, port)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=ranks)
    rgb, seg = cameras()
    slots = -(-COUNT // ranks)

    def decode(frame):
        if scenario == "fail" and rank == 1:
            raise OSError("bad image")
        share = [(rgb[c], seg[c]) for c in range(rank, COUNT, ranks)]
        return dp.pack_share(share, slots, HEIGHT, WIDTH)

    def upload(frame, decoded):
        views, _ = dp.exchange_views(decoded, COUNT, ranks, "cpu", clock=time.perf_counter)
        return views

    loader = dp.ViewPrefetcher(decode, upload, agree=dp.all_ranks_ok("cpu"), clock=time.perf_counter)
    loader.submit(1)
    if scenario == "fail":
        expected = OSError if rank == 1 else RuntimeError
        with pytest.raises(expected):
            loader.get(1)
    else:
        views = loader.get(1)
        assert len(views) == COUNT
        for c, (image, mask) in enumerate(views):
            assert torch.equal(image, rgb[c]) and torch.equal(mask, seg[c])
    loader.close()
    dist.destroy_process_group()


def spawn_ranks(ranks, scenario):
    store = dp.open_rendezvous()
    context = mp.spawn(exchange_worker, args=(ranks, store.port, scenario), nprocs=ranks, join=False)
    started = time.time()
    while not context.join(timeout=1):
        assert time.time() - started < 60, "ranks did not finish within 60 s"


@pytest.mark.parametrize("ranks", [2, 3, 6])  # 3 and 6 split 5 cameras unevenly or leave ranks empty
def test_exchange_restores_camera_order(ranks):
    spawn_ranks(ranks, "ok")


def test_decode_failure_ends_every_rank():
    spawn_ranks(2, "fail")
