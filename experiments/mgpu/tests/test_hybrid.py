import pytest

from experiments.mgpu import hybrid
from experiments.mgpu.bench import matrix, run_matrix


def config(*flags):
    return hybrid.parse_args(["--seq", "basketball", "--groups", "2", "--ranks-per-group", "2",
                              "--N", "40", "--L", "20", *flags])


@pytest.mark.parametrize("groups", [1, 2, 4, 12])
def test_frame_and_rank_ownership(groups):
    frames = {frame: group for group in range(groups) for frame in hybrid.group_frames(group, groups, 10)}
    assert frames == {frame: frame % groups for frame in range(1, 10)}
    assert [rank for group in range(groups) for rank in hybrid.group_ranks(group, 2)] == list(range(groups * 2))


def test_cli_and_result_name():
    args = config("--frames", "4", "--backend", "gloo", "--devices", "0,0,0,0", "--eval", "skip",
                  "--reg", "rank0", "--compile", "--tag", "_t7")
    assert args.devices == [0] * 4
    assert hybrid.output_name(args) == "hy_N40L20_f2b2_rank0_c_4_t7"
    assert config().devices == [0, 1, 2, 3]


@pytest.mark.parametrize("flags", [
    ("--groups", "0"), ("--L", "41"), ("--devices", "0,1"), ("--devices", "0,0,0,0"),
])
def test_invalid_cli(flags):
    with pytest.raises(SystemExit) as error:
        config(*flags)
    assert error.value.code == 2


def test_mean_and_median_exclude_both_ends():
    # Trim two times from each end, leaving gaps of 1, 1 and 6 seconds.
    times = [0, 2, 10, 11, 12, 18, 30, 61]
    events = [dict(ev="frame_end", time=stamp, worker=frame % 2, train_ms=100.0)
              for frame, stamp in enumerate(times, start=1)]
    rank = dict(warmup_s=0.0, compile_s=0.0, load=[0.0] * 5,
                replica_max_diff=0.0, peak_allocated_bytes=0, peak_reserved_bytes=0)
    timing = hybrid.timing_summary(events, [rank], config(), 1.0)
    assert timing["frame_interval_s"] == 8 / 3
    assert timing["frame_interval_median_s"] == 1
    short = hybrid.timing_summary(events[:5], [rank], config(), 1.0)
    assert short["frame_interval_s"] is None and short["frame_interval_median_s"] is None


@pytest.mark.parametrize("plan", ["full", "second"])
@pytest.mark.parametrize("groups,batch", [(2, 4), (4, 2)])
@pytest.mark.parametrize("prefix,frames,evaluation", [("H", 50, "none"), ("HT", 20, "skip")])
def test_hybrid_matrix_jobs(plan, groups, batch, prefix, frames, evaluation):
    job_id = f"{prefix}-f{groups}b{batch}"
    assert job_id not in {row["id"] for row in matrix.plan(plan, 7)}
    entry = next(row for row in matrix.plan(plan, 8, "tennis") if row["id"] == job_id)
    args = hybrid.parse_args(entry["cmd"][2:])
    assert (args.groups, args.ranks_per_group, args.N, args.L) == (groups, batch, groups * 62, 62)
    assert args.eval == evaluation and args.frames == frames
    assert args.compile and args.reg == "shard" and args.backend == "nccl"
    assert entry["out"] == f"tennis/{hybrid.output_name(args)}.json"
    local = run_matrix.prepare(entry, local=True, frames_cap=4)
    args = hybrid.parse_args(local["cmd"][2:])
    assert args.backend == "gloo" and args.devices == [0] * 8 and args.frames == 4
    assert local["out"] == f"tennis/{hybrid.output_name(args)}.json"
