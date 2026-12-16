"""--transport d2d: CPU checks in pytest; the CUDA IPC check runs with python -m.

    experiments/g0/.venv/bin/python \
        -m experiments.mgpu.tests.test_handoff_d2d
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest
import torch
import torch.multiprocessing as mp
from torch.multiprocessing import ProcessExitedException

from experiments.mgpu.handoff import (
    DeviceMailbox, enqueue_packet, launch, map_tensors, parse_args, send_handoff,
)
from experiments.mgpu.tests.test_handoff import (
    CrashingTrainer, RecordedTrainer, SlowReceiverTrainer, WarmupTrainer, config_for,
    worker_is_alive, worker_pids,
)


def d2d_config(tmp_path, **kwargs):
    config = config_for(tmp_path, **kwargs)
    config.transport = "d2d"
    return config


def sample_packet(device="cpu", seed=0, scale=1):
    gen = torch.Generator().manual_seed(seed)
    weird = torch.tensor([float("nan"), -0.0, float("inf"), 1e-45])
    params = {
        "means3D": torch.randn(37, 3, generator=gen) * scale,
        "unnorm_rotations": torch.randn(37, 4, generator=gen).t(),  # not contiguous
        "weird": weird * scale,
        "half": torch.randn(5, generator=gen).half(),
        "empty": torch.zeros(0, 3),
    }
    opt = {
        "state": {index: {"step": torch.tensor(float(seed + index)),  # stays on the CPU
                          "exp_avg": torch.randn(37, generator=gen).to(device),
                          "flags": torch.rand(9, generator=gen).gt(0.5).to(device)}
                  for index in range(3)},
        "param_groups": [{"lr": 1e-3, "params": [0, 1, 2], "betas": (0.9, 0.99)}],
    }
    prev = {"pts": torch.arange(12, dtype=torch.int64).reshape(3, 4), "count": torch.tensor(seed)}
    return {"init": {"params": map_tensors(params, lambda t: t.to(device)), "opt": opt},
            "prev": map_tensors(prev, lambda t: t.to(device))}


def raw_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def assert_bitwise(actual, expected, path="packet"):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), path
        assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape), path
        assert not actual.requires_grad, path
        assert torch.equal(raw_bytes(actual), raw_bytes(expected)), path
    elif isinstance(expected, dict):
        assert type(actual) is dict and actual.keys() == expected.keys(), path
        for key in expected:
            assert_bitwise(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for index, (item, reference) in enumerate(zip(actual, expected)):
            assert_bitwise(item, reference, f"{path}[{index}]")
    else:
        assert actual == expected, path


def devices_of(value):
    found = []
    map_tensors(value, lambda tensor: found.append(tensor.device.type))
    return found


class Recorder:
    def __init__(self):
        self.rows = []

    def __call__(self, kind, frame, **fields):
        self.rows.append(dict(ev=kind, frame=frame, **fields))


def send(mailbox, packet, frame, event=None):
    mailbox.send(packet, frame, time.perf_counter(), 0.0, event)


def sender_entry(queue_box, d2d_box, device, rounds, done):
    torch.multiprocessing.set_sharing_strategy("file_system")
    if device != "cpu":
        torch.cuda.set_device(torch.device(device))
    events = Recorder()
    for frame in range(rounds):
        packet = sample_packet(device, seed=frame, scale=frame + 1)
        enqueue_packet(packet, frame, (queue_box,), time.perf_counter(), 0.0, events)
        send(d2d_box, packet, frame, events)
    # The sender keeps its buffers until the receiver has compared everything.
    assert done.wait(timeout=120)
    d2d_box.collect_acks(block=False)
    assert not d2d_box.pending
    queue_box.put([row for row in events.rows])


def check_transports_match(device, rounds=3):
    """Send the same packets both ways from a spawned process and compare."""
    ctx = mp.get_context("spawn")
    receiver_device = 0 if device == "cpu" else torch.device(device).index or 0
    queue_box, d2d_box, done = ctx.Queue(), DeviceMailbox(ctx, receiver_device), ctx.Event()
    process = ctx.Process(target=sender_entry, args=(queue_box, d2d_box, device, rounds, done))
    process.start()
    try:
        timings = []
        for frame in range(rounds):
            queue_frame, from_queue = queue_box.get(timeout=120)
            d2d_frame, from_d2d, arrived_at = d2d_box.receive(timeout=120)
            timings.append((time.perf_counter() - arrived_at) * 1000)
            assert queue_frame == d2d_frame == frame + 1
            expected = sample_packet("cpu", seed=frame, scale=frame + 1)
            assert_bitwise(from_queue, expected)
            assert_bitwise(from_d2d, expected)
            assert set(devices_of(from_queue)) == {"cpu"}
            kind = "cpu" if device == "cpu" else "cuda"
            assert devices_of(from_d2d) == [
                "cpu" if tensor.device.type == "cpu" else kind
                for tensor in _tensors(sample_packet(device, seed=frame))]
        done.set()
        events = queue_box.get(timeout=120)
        exit_code(process)
    finally:
        if process.is_alive():
            process.kill()
            process.join()
    return events, timings


def exit_code(process, timeout=60):
    # Not join(): torch_shm_manager can inherit the sentinel pipe (see wait_for_workers).
    deadline = time.monotonic() + timeout
    while process.exitcode is None:
        assert time.monotonic() < deadline, "sender did not exit"
        time.sleep(0.05)
    assert process.exitcode == 0


def _tensors(packet):
    found = []
    map_tensors(packet, found.append)
    return found


def test_transport_flag(tmp_path):
    base = ["--seq", "tiny", "--N", "7", "--L", "3", "--workers", "2", "--devices", "0,1"]
    assert parse_args(base).transport == "queue"
    assert parse_args([*base, "--transport", "d2d"]).transport == "d2d"
    with pytest.raises(SystemExit):
        parse_args([*base, "--transport", "ipc"])
    with pytest.raises(SystemExit):
        parse_args(["--seq", "tiny", "--N", "7", "--L", "7", "--transport", "d2d"])
    with pytest.raises(SystemExit):
        parse_args(["--seq", "tiny", "--N", "7", "--L", "7", "--sequential", "--transport", "d2d"])


def test_transports_deliver_bitwise_identical_packets():
    events, _ = check_transports_match("cpu")
    sent = [row for row in events if row["ev"] == "handoff_sent"]
    queue_rows = [row for row in sent if "transport" not in row]
    d2d_rows = [row for row in sent if row.get("transport") == "d2d"]
    assert len(queue_rows) == len(d2d_rows) == 3
    assert [row["bytes"] for row in queue_rows] == [row["bytes"] for row in d2d_rows]
    assert set(queue_rows[0]) == {"ev", "frame", "send_ms", "bytes", "copy_ms", "cpu_ms", "queue_ms"}
    # Two buffers: the third send reuses one, after the receiver acked it.
    assert all(row["slot"] in (0, 1) for row in d2d_rows)


def test_buffer_is_not_reused_before_ack():
    ctx = mp.get_context("spawn")
    mailbox = DeviceMailbox(ctx, 0)
    events = Recorder()
    packets = [{"init": {"params": torch.full((64,), float(value))}, "prev": torch.tensor([value])}
               for value in (1, 2, 3)]
    send(mailbox, packets[0], 0, events)
    send(mailbox, packets[1], 1, events)
    assert mailbox.pending == {0, 1}

    third = threading.Thread(target=send, args=(mailbox, packets[2], 2, events))
    third.start()
    time.sleep(0.5)
    assert third.is_alive(), "the sender overwrote a buffer before it was acked"
    # Read the first message the way a slow receiver would, without acking it.
    frame, slot, message = mailbox.inbox.get(timeout=10)
    assert (frame, slot) == (1, 0)
    assert torch.equal(message["init"]["params"], packets[0]["init"]["params"])
    assert torch.equal(message["prev"], packets[0]["prev"])

    mailbox.acks.put(slot)
    third.join(timeout=10)
    assert not third.is_alive()
    assert [row["slot"] for row in events.rows] == [0, 1, 0]
    assert events.rows[2]["ack_wait_ms"] >= 400
    # The acked buffer now holds the third packet; the sender reused it only now.
    assert torch.equal(message["init"]["params"], packets[2]["init"]["params"])

    frame, packet, _ = mailbox.receive(timeout=10)
    assert frame == 2 and torch.equal(packet["init"]["params"], packets[1]["init"]["params"])
    frame, packet, _ = mailbox.receive(timeout=10)
    assert frame == 3 and torch.equal(packet["init"]["params"], packets[2]["init"]["params"])
    # Received packets are private copies: later sends cannot change them.
    send(mailbox, {"init": {"params": torch.zeros(64)}, "prev": torch.tensor([0])}, 3)
    assert torch.equal(packet["init"]["params"], packets[2]["init"]["params"])
    mailbox.collect_acks(block=False)
    assert mailbox.pending == {1} or mailbox.pending == {0}
    mailbox.close()


def test_missing_ack_times_out_without_overwriting(monkeypatch):
    ctx = mp.get_context("spawn")
    mailbox = DeviceMailbox(ctx, 0)
    monkeypatch.setattr(DeviceMailbox, "ack_timeout", 0.2)
    for value in (1, 2):
        send(mailbox, {"init": {"params": torch.full((8,), float(value))}, "prev": torch.tensor(1)}, value)
    with pytest.raises(RuntimeError, match="no buffer ack"):
        send(mailbox, {"init": {"params": torch.full((8,), 9.0)}, "prev": torch.tensor(1)}, 3)
    values = [mailbox.inbox.get(timeout=10)[2]["init"]["params"][0].item() for _ in range(2)]
    assert values == [1.0, 2.0]
    mailbox.close()


def test_layout_change_allocates_new_buffer():
    ctx = mp.get_context("spawn")
    mailbox = DeviceMailbox(ctx, 0)
    send(mailbox, {"init": {"params": torch.ones(4)}, "prev": torch.tensor(1)}, 0)
    assert mailbox.receive(timeout=10)[1]["init"]["params"].tolist() == [1.0] * 4
    send(mailbox, {"init": {"params": torch.arange(6.0).reshape(2, 3)}, "prev": torch.tensor(1)}, 1)
    assert mailbox.receive(timeout=10)[1]["init"]["params"].tolist() == [[0, 1, 2], [3, 4, 5]]
    mailbox.close()


def test_send_handoff_routes_by_mailbox(tmp_path):
    ctx = mp.get_context("spawn")
    mailbox = DeviceMailbox(ctx, 0)
    trainer = WarmupTrainer(config_for(tmp_path), rank=0, frame0_path=None)
    state = {"frame": 4, "step": 3, "adam_step": 10}
    events = Recorder()
    send_handoff(trainer, state, torch.tensor([4, 3]), 4, mailbox, events)
    frame, packet, _ = mailbox.receive(timeout=10)
    assert frame == 5 and packet["init"]["params"].tolist() == [4, 3]
    assert packet["init"]["opt"]["step"].item() == 13
    [row] = events.rows
    assert row["transport"] == "d2d" and row["bytes"] == 5 * torch.tensor(0).element_size()
    assert {"send_ms", "copy_ms", "cpu_ms", "queue_ms", "ack_wait_ms"} <= row.keys()
    mailbox.close()


def run_both(tmp_path, trainer, **kwargs):
    results = {}
    for transport in ("queue", "d2d"):
        directory = tmp_path / transport
        directory.mkdir()
        config = config_for(directory, **kwargs)
        config.transport = transport
        path = launch(config, trainer)
        events = [json.loads(line) for line in path.with_suffix(".events.jsonl").read_text().splitlines()]
        results[transport] = json.loads(path.read_text()), events
    return results


@pytest.mark.parametrize("workers,release", [(2, 3), (3, 7)])
def test_spawned_d2d_matches_queue(tmp_path, workers, release):
    results = run_both(tmp_path, WarmupTrainer, workers=workers, release=release, frames=7)
    (queue, queue_events), (d2d, d2d_events) = results["queue"], results["d2d"]
    assert d2d["complete"] and d2d["frames_done"] == 7

    def frames(result):  # Everything but the wall-clock training time.
        return [{key: value for key, value in row.items() if key != "seconds"}
                for row in result["per_frame"]]

    assert frames(d2d) == frames(queue)
    assert all("sources" in row for row in frames(d2d)[1:])
    assert "transport" not in queue["config"] and d2d["config"]["transport"] == "d2d"
    assert d2d["timing"]["handoff_bytes"] == queue["timing"]["handoff_bytes"]

    def kinds(events):
        return [(row["ev"], row["frame"], row["worker"]) for row in events]

    assert sorted(kinds(d2d_events)) == sorted(kinds(queue_events))
    for row in queue_events:
        assert "transport" not in row
    for row in d2d_events:
        if row["ev"] in ("handoff_sent", "handoff_recv"):
            assert row["transport"] == "d2d"
        if row["ev"] == "handoff_sent":
            assert row["ack_wait_ms"] >= 0 and row["slot"] in (0, 1)


def test_d2d_last_packet_survives_delayed_receiver(tmp_path):
    config = d2d_config(tmp_path, release=7, frames=4)
    config.sender_finished = mp.get_context("spawn").Event()
    result = json.loads(launch(config, SlowReceiverTrainer).read_text())
    assert result["per_frame"][3]["sources"]["init"] == [2, config.L]


def test_d2d_abnormal_worker_exit(tmp_path):
    config = d2d_config(tmp_path)
    with pytest.raises(ProcessExitedException, match="process 1 terminated with exit code 9"):
        launch(config, CrashingTrainer)
    assert [path.name for path in (tmp_path / "tiny").iterdir()] == ["frame0.pt"]


@pytest.mark.parametrize("worker,frame", [(0, 1), (1, 2), (0, 3), (1, 6)])
def test_d2d_injected_failure_does_not_hang(tmp_path, worker, frame):
    script = (
        "from experiments.mgpu.tests.test_handoff_d2d import d2d_config, launch, RecordedTrainer\n"
        "from pathlib import Path\n"
        "import sys\n"
        "launch(d2d_config(Path(sys.argv[1]), frames=7), RecordedTrainer)\n"
    )
    env = dict(os.environ, MGPU_FAIL_WORKER=str(worker), MGPU_FAIL_FRAME=str(frame))
    with (tmp_path / "launcher.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None or any(map(worker_is_alive, worker_pids(tmp_path))):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)
    log = (tmp_path / "launcher.log").read_text()
    assert f"RuntimeError: injected failure in worker {worker}, frame {frame}, step 5" in log
    pids = worker_pids(tmp_path)
    assert len(pids) == 2 and not any(map(worker_is_alive, pids))
    assert [path.name for path in (tmp_path / "tiny").iterdir()] == ["frame0.pt"]


def check_gpu(device="cuda:0", rounds=4):
    events, timings = check_transports_match(device, rounds)
    sent = [row for row in events if row["ev"] == "handoff_sent"]
    for row in sent:
        print(json.dumps({key: (round(value, 3) if isinstance(value, float) else value)
                          for key, value in row.items()}), flush=True)
    print(f"{rounds} packets on {device}: queue and d2d bitwise equal; "
          f"d2d receive copy+ack ms {[round(ms, 3) for ms in timings]}", flush=True)


def check_gpu_no_host_copy(device="cuda:0"):
    """Profile one realistic-size d2d send and receive in two processes."""
    ctx = mp.get_context("spawn")
    box, done = DeviceMailbox(ctx, torch.device(device).index or 0), ctx.Event()
    report = ctx.Queue()
    process = ctx.Process(target=profiled_sender, args=(box, device, report, done))
    process.start()
    try:
        from torch.profiler import ProfilerActivity, profile

        torch.cuda.set_device(torch.device(device))
        box.receive(timeout=120)  # Warm up: opens the IPC handle and the context.
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _, packet, arrived_at = box.receive(timeout=120)
            recv_ms = (time.perf_counter() - arrived_at) * 1000
        received = memcpy_kinds(prof)
        sender = report.get(timeout=120)
        done.set()
        exit_code(process)
        megabytes = sum(t.numel() * t.element_size() for t in _tensors(packet)) / 2**20
        print(f"profiled {megabytes:.1f} MiB packet: sender memcpy {sender['memcpy']}, "
              f"receiver memcpy {received}, sender event {sender['event']}, "
              f"receiver copy+ack {recv_ms:.2f} ms", flush=True)
        for kinds in (sender["memcpy"], received):
            assert not any("DtoH" in kind or "HtoD" in kind for kind in kinds), kinds
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def memcpy_kinds(prof):
    kinds = {}
    for item in prof.events():
        name = item.name
        if name.startswith("Memcpy") or name.startswith("cudaMemcpy"):
            kinds[name] = kinds.get(name, 0) + 1
    return kinds


def profiled_sender(box, device, report, done):
    from torch.profiler import ProfilerActivity, profile

    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.cuda.set_device(torch.device(device))
    gen = torch.Generator(device=device).manual_seed(0)
    # About the size of the basketball packet: 300k Gaussians.
    params = {key: torch.randn(300_000, width, device=device, generator=gen)
              for key, width in (("means3D", 3), ("rgb_colors", 3), ("unnorm_rotations", 4),
                                 ("logit_opacities", 1), ("log_scales", 3), ("cam_m", 3))}
    opt = {"state": {i: {"step": torch.tensor(5.0), "exp_avg": torch.randn_like(p),
                         "exp_avg_sq": torch.rand_like(p)} for i, p in enumerate(params.values())}}
    packet = {"init": {"params": params, "opt": opt},
              "prev": {"pts": params["means3D"].clone(), "col": params["rgb_colors"].clone()}}
    events = Recorder()
    send(box, packet, 0, events)
    box.collect_acks(block=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        send(box, packet, 1, events)
    report.put({"memcpy": memcpy_kinds(prof), "event": {
        key: round(value, 3) if isinstance(value, float) else value for key, value in events.rows[-1].items()}})
    assert done.wait(timeout=120)


if __name__ == "__main__":
    check_gpu()
    check_gpu_no_host_copy()
