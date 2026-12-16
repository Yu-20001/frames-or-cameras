from contextlib import contextmanager
import json
import os
from pathlib import Path
from queue import Queue
import random
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from torch.multiprocessing import ProcessExitedException

from experiments.mgpu.handoff import (
    DynamicTrainer, launch, output_name, parse_args, timing_summary, worker_frames,
)


class FakeTrainer:
    gpu_name = "CPU"
    gaussians = 1

    def __init__(self, config, rank, frame0_path):
        self.n_iter = config.N

    def decode(self, frame):
        return frame

    def upload_views(self, frame, decoded):
        assert decoded == frame
        return frame

    def frame0_result(self):
        return {"frame": 0}

    def first_packet(self):
        base = torch.tensor([0, self.n_iter])
        return {"init": {"params": base, "opt": {"step": torch.tensor(self.n_iter)}},
                "prev": base}

    def upload_packet(self, packet):
        assert packet["init"]["params"].device.type == "cpu"
        assert packet["init"]["opt"]["step"].device.type == "cpu"
        assert packet["prev"].device.type == "cpu"
        return packet

    def start(self, packet):
        init = packet["init"]["params"]
        ref = init.clone()
        state = {
            "sources": {"init": init.tolist(), "ref": ref.tolist(), "prev": packet["prev"].tolist()},
            "adam_step": packet["init"]["opt"]["step"].item(),
            "step": 0,
            "samples": [],
        }
        return state, ref

    def step(self, state, views, todo):
        if not state["samples"]:
            assert todo == []
        todo.append(views)
        state["samples"].append([random.random(), torch.rand(()).item()])
        state["step"] += 1
        state["frame"] = views
        return state

    def snapshot(self, state):
        return {"params": torch.tensor([state["frame"], state["step"]]),
                "opt": {"step": torch.tensor(state["adam_step"] + state["step"])}}

    def sync(self):
        pass

    def finish(self, state, views, frame, save_dir):
        assert state["step"] == self.n_iter
        return {key: state[key] for key in ("sources", "adam_step", "samples")}


class WarmupTrainer(FakeTrainer):
    def __init__(self, config, rank, frame0_path):
        super().__init__(config, rank, frame0_path)
        self.rank = rank
        self.workers = config.workers
        self.device = torch.device("cuda", rank)
        self.cuda_rng = torch.Generator().manual_seed(rank)
        self.f0 = {"vars": {"neighbors": torch.zeros(1)}}
        self.warmup_calls = []

    def warmup(self, rank, mailboxes):
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        torch_rng = torch.get_rng_state()
        cuda_rng = self.cuda_rng.get_state()
        with patch.object(torch.cuda, "get_rng_state", lambda device: self.cuda_rng.get_state()), \
             patch.object(torch.cuda, "set_rng_state", lambda state, device: self.cuda_rng.set_state(state)):
            DynamicTrainer.warmup(self, rank, mailboxes)
        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert torch.equal(torch.get_rng_state(), torch_rng)
        assert torch.equal(self.cuda_rng.get_state(), cuda_rng)
        assert self.f0["vars"]["neighbors"].item() == 0
        exchange = ["send", "sync", "recv"] if self.workers > 1 else []
        assert self.warmup_calls == ["start", *["step"] * 5, *exchange, "sync"]

    def sync(self):
        self.warmup_calls.append("sync")
        super().sync()

    def start(self, packet, *, frame0=None):
        if frame0 is not None:
            self.warmup_calls.append("start")
            frame0["vars"]["neighbors"].add_(1)
        return super().start(packet)

    def step(self, state, views, todo):
        if views == 0:
            self.warmup_calls.append("step")
            np.random.random()
            torch.rand((), generator=self.cuda_rng)
        return super().step(state, views, todo)

    def snapshot(self, state):
        packet = super().snapshot(state)
        if state["frame"] == 0:
            self.warmup_calls.append("send")
            packet["rank"] = self.rank
        return packet

    def upload_packet(self, packet):
        if "rank" in packet["init"]:
            self.warmup_calls.append("recv")
            assert packet["init"]["rank"] == (self.rank - 1) % self.workers
            assert packet["init"]["params"].tolist() == [0, 5]
            assert packet["init"]["opt"]["step"].item() == self.n_iter + 5
        return super().upload_packet(packet)


class CrashingTrainer(FakeTrainer):
    def step(self, state, views, todo):
        if views == 2:
            os._exit(9)
        return super().step(state, views, todo)


class SlowReceiverTrainer(FakeTrainer):
    def __init__(self, config, rank, frame0_path):
        super().__init__(config, rank, frame0_path)
        self.sender_finished = config.sender_finished

    def decode(self, frame):
        if frame == 3:
            assert self.sender_finished.wait(timeout=30)
            time.sleep(3)  # Let the sender's shared-memory manager expire if it exits early.
        return super().decode(frame)

    def finish(self, state, views, frame, save_dir):
        result = super().finish(state, views, frame, save_dir)
        if frame == 2:
            self.sender_finished.set()
        return result


class ReadinessTrainer(FakeTrainer):
    def __init__(self, config, rank, frame0_path):
        super().__init__(config, rank, frame0_path)
        self.out = Path(config.out)
        self.rank = rank

    def decode(self, frame):
        if frame == 2:
            wait_until((self.out / "first-views-0").is_file, 10)
            time.sleep(0.5)
        return super().decode(frame)

    def upload_views(self, frame, decoded):
        views = super().upload_views(frame, decoded)
        (self.out / f"first-views-{self.rank}").touch()
        return views

    def start(self, packet):
        assert (self.out / "first-views-1").is_file()
        return super().start(packet)


class RecordedTrainer(FakeTrainer):
    def __init__(self, config, rank, frame0_path):
        super().__init__(config, rank, frame0_path)
        self.out = Path(config.out)
        (self.out / f"worker-{rank}-{os.getpid()}").touch()


class WarmupFailureTrainer(WarmupTrainer, RecordedTrainer):
    def warmup(self, rank, mailboxes):
        if rank == 1:
            mailboxes[rank].get()
        super().warmup(rank, mailboxes)

    def step(self, state, views, todo):
        if self.rank == 0 and views == 0:
            raise RuntimeError("injected warmup failure")
        return super().step(state, views, todo)


class LongTrainer(RecordedTrainer):
    def step(self, state, views, todo):
        (self.out / "training").touch()
        time.sleep(60)
        return super().step(state, views, todo)


def config_for(tmp_path, workers=2, release=3, tag="", frames=6):
    seq_dir = tmp_path / "tiny"
    seq_dir.mkdir(exist_ok=True)
    (seq_dir / "frame0.pt").touch()
    return parse_args(["--seq", "tiny", "--frames", str(frames), "--N", "7", "--L", str(release),
                       "--workers", str(workers), "--devices", ",".join(["0"] * workers),
                       "--out", str(tmp_path), "--tag", tag])


def worker_pids(tmp_path):
    return [int(path.name.rsplit("-", 1)[1]) for path in tmp_path.glob("worker-*-*")]


def worker_is_alive(pid):
    try:
        proc_stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return proc_stat.rsplit(")", 1)[1].split()[0] != "Z"


def wait_until(condition, timeout):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition did not become true before timeout"
        time.sleep(0.05)


@contextmanager
def fake_launcher(tmp_path, trainer):
    script = (
        f"from experiments.mgpu.tests.test_handoff import config_for, launch, {trainer.__name__}\n"
        "from pathlib import Path\n"
        "import sys\n"
        f"launch(config_for(Path(sys.argv[1]), frames=7), {trainer.__name__})\n"
    )
    with (tmp_path / "launcher.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None or any(map(worker_is_alive, worker_pids(tmp_path))):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)


def test_frame_assignment_and_name(tmp_path):
    assigned = [list(worker_frames(rank, 3, 9)) for rank in range(3)]
    assert assigned == [[1, 4, 7], [2, 5, 8], [3, 6]]
    assert list(worker_frames(1, 3, 2)) == []
    assert output_name(config_for(tmp_path, tag="_camera")) == "ho_N7L3_w2_6_camera"


@pytest.mark.parametrize("workers,release", [(2, 3), (1, 3), (1, 7)])
def test_spawned_training_matches_wfc_sources(tmp_path, workers, release):
    config = config_for(tmp_path, workers, release)
    result_path = launch(config, WarmupTrainer)
    result = json.loads(result_path.read_text())
    events = [json.loads(line) for line in result_path.with_suffix(".events.jsonl").read_text().splitlines()]
    assert result["complete"] and result["frames_done"] == config.frames
    assert result["per_frame"][0] == {"frame": 0}
    assert all(event["frame"] > 0 for event in events)
    assert 0 < result["timing"]["warmup_s"] <= result["timing"]["startup_s"]
    expected = [
        {"init": [0, 7], "ref": [0, 7], "prev": [0, 7]},
        {"init": [1, release], "ref": [1, release], "prev": [0, 7]},
        {"init": [2, release], "ref": [2, release], "prev": [1, release]},
        {"init": [3, release], "ref": [3, release], "prev": [2, release]},
        {"init": [4, release], "ref": [4, release], "prev": [3, release]},
    ]
    for frame, row in enumerate(result["per_frame"][1:], 1):
        assert row["frame"] == frame
        assert row["sources"] == expected[frame - 1]
        assert row["adam_step"] == config.N + (frame - 1) * release
        seed = config.seed * 1000 + frame
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed)
        assert row["samples"] == [[rng.random(), torch.rand((), generator=gen).item()]
                                  for _ in range(config.N)]

        frame_events = [event for event in events if event["frame"] == frame]
        assert all(event["worker"] == (frame - 1) % workers for event in frame_events)
        names = ["frame_start", "frame_end", "eval_end"]
        if frame > 1:
            names.insert(0, "handoff_recv")
        if frame < config.frames - 1:
            names.insert(names.index("frame_end") + int(release == config.N), "handoff_sent")
        assert [event["ev"] for event in frame_events] == names
    byte_count = (2 + 1 + 2) * torch.tensor(0).element_size()
    assert result["timing"]["handoff_bytes"] == byte_count


@pytest.mark.parametrize("sends,receives,expected", [
    ([(0, 100), (1, 200), (0, 10), (1, 20), (0, 30)],
     [(1, 300), (0, 400), (1, 40), (0, 60)], {"send": 20, "recv": 50}),
    ([(0, 100), (1, 200)], [(1, 300), (0, 400), (1, 40)], {"send": None, "recv": 40}),
    ([(0, 100)], [(1, 300)], {"send": None, "recv": None}),
    ([], [], {"send": None, "recv": None}),
])
def test_handoff_timing_excludes_first_per_worker(tmp_path, sends, receives, expected):
    events = [dict(ev="handoff_sent", worker=worker, send_ms=ms, bytes=1) for worker, ms in sends]
    events += [dict(ev="handoff_recv", worker=worker, recv_ms=ms, queue_wait_ms=ms)
               for worker, ms in receives]
    timing = timing_summary(events, config_for(tmp_path), startup_s=2, warmup_s=1)
    assert timing["handoff_ms"] == expected
    assert timing["idle_s"] == pytest.approx([
        sum(ms for rank, ms in receives if rank == worker) / 1000 for worker in range(2)
    ])


def test_warmup_failure_stops_workers(tmp_path):
    with fake_launcher(tmp_path, WarmupFailureTrainer) as process:
        assert process.wait(timeout=15) != 0
        assert "RuntimeError: injected warmup failure" in (tmp_path / "launcher.log").read_text()
        assert not any(map(worker_is_alive, worker_pids(tmp_path)))
    assert [path.name for path in (tmp_path / "tiny").iterdir()] == ["frame0.pt"]


def test_single_worker_warmup_does_not_use_mailbox(tmp_path):
    trainer = WarmupTrainer(config_for(tmp_path, workers=1), rank=0, frame0_path=None)
    trainer.warmup(0, [None])


def test_warmup_consumes_neighbor_packet(tmp_path):
    trainer = WarmupTrainer(config_for(tmp_path), rank=0, frame0_path=None)
    incoming, outgoing = Queue(), Queue()
    incoming.put((0, {"init": {"params": torch.tensor([0, 5]), "rank": 1,
                               "opt": {"step": torch.tensor(trainer.n_iter + 5)}},
                      "prev": torch.tensor([0, trainer.n_iter])}))
    with patch.object(torch.Tensor, "share_memory_", lambda tensor: tensor):
        trainer.warmup(0, [incoming, outgoing])
    assert incoming.empty()
    frame, packet = outgoing.get_nowait()
    assert frame == 0 and packet["init"]["rank"] == 0


@pytest.mark.parametrize("worker,frame", [(0, 1), (0, 3), (1, 2), (1, 6)])
def test_injected_failure_from_spawned_worker(tmp_path, monkeypatch, worker, frame):
    monkeypatch.setenv("MGPU_FAIL_WORKER", str(worker))
    monkeypatch.setenv("MGPU_FAIL_FRAME", str(frame))
    with fake_launcher(tmp_path, RecordedTrainer) as process:
        assert process.wait(timeout=15) != 0
        log = (tmp_path / "launcher.log").read_text()
        assert "Traceback (most recent call last)" in log
        assert f"RuntimeError: injected failure in worker {worker}, frame {frame}, step 5" in log
        pids = worker_pids(tmp_path)
        assert len(pids) == 2 and not any(map(worker_is_alive, pids))
    assert [path.name for path in (tmp_path / "tiny").iterdir()] == ["frame0.pt"]


def test_startup_waits_for_first_view_uploads(tmp_path):
    config = config_for(tmp_path, frames=3)
    result = json.loads(launch(config, ReadinessTrainer).read_text())
    assert result["timing"]["startup_s"] >= 0.5


def test_killing_launcher_stops_workers(tmp_path):
    with fake_launcher(tmp_path, LongTrainer) as process:
        wait_until((tmp_path / "training").is_file, 15)
        pids = worker_pids(tmp_path)
        assert len(pids) == 2 and all(map(worker_is_alive, pids))
        process.kill()
        assert process.wait(timeout=5) == -signal.SIGKILL
        wait_until(lambda: not any(map(worker_is_alive, pids)), 10)


def test_last_packet_survives_delayed_receiver(tmp_path):
    config = config_for(tmp_path, release=7, frames=4)
    config.sender_finished = mp.get_context("spawn").Event()
    result = json.loads(launch(config, SlowReceiverTrainer).read_text())
    assert result["per_frame"][3]["sources"]["init"] == [2, config.L]


def test_abnormal_worker_exit(tmp_path):
    config = config_for(tmp_path)
    with pytest.raises(ProcessExitedException, match="process 1 terminated with exit code 9"):
        launch(config, CrashingTrainer)
    assert [path.name for path in (tmp_path / "tiny").iterdir()] == ["frame0.pt"]
