"""Run, resume and archive a benchmark matrix from a single node."""

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import time

if __package__:
    from .matrix import P0_PLANS, PLANS, SEQ, SEQUENCES, plan, with_warmup
else:
    from matrix import P0_PLANS, PLANS, SEQ, SEQUENCES, plan, with_warmup


EXPERIMENTS = Path(__file__).resolve().parents[2]
LOCAL_TEST_FLAG = "--allow-gpu-mismatch-for-local-test"
MIN_A100_80GB_MIB = 80_000
GPU_CHECK_RC = 3
GPU_STATE_FIELDS = ("index", "timestamp", "temperature.gpu", "power.draw", "clocks.sm",
                    "clocks.mem", "clocks_throttle_reasons.active")
# Modal list prices (US$ per second) for the p0 containers, 2026-11-27.
USD_A100_80GB_S = 0.000694
USD_CORE_S, USD_GIB_S = 0.0000131, 0.00000222
CORES_PER_GPU, GIB_PER_GPU = 4, 24


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def record_launch(path, limit):
    """Persist an attempt count for one function and run name."""
    try:
        previous = json.loads(path.read_text())["attempts"]
    except FileNotFoundError:
        previous = 0
    count = previous + 1
    write_json(path, {"attempts": count, "limit": limit})
    return count, count <= limit


def probe(*command):
    try:
        result = subprocess.run(command, cwd=EXPERIMENTS, capture_output=True, text=True,
                                timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def environment():
    import torch

    return {
        "nvidia_smi": probe("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cpu_cores": os.cpu_count(),
        "dev_shm": probe("df", "-h", "/dev/shm"),
        "git_commit": probe("git", "rev-parse", "HEAD"),
    }


def gpu_problem(listing, gpus):
    """Why `nvidia-smi --query-gpu=index,name,memory.total` is not all 80 GB A100s."""
    if not listing:
        return "nvidia-smi listed no GPUs"
    rows = [[field.strip() for field in line.split(",")] for line in listing.splitlines()]
    wrong = [", ".join(row) for row in rows
             if len(row) != 3 or "A100" not in row[1] or not row[2].isdigit()
             or int(row[2]) < MIN_A100_80GB_MIB]
    if wrong:
        return f"not an 80 GB A100 (index, name, MiB): {'; '.join(wrong)}"
    if len(rows) < gpus:
        return f"{len(rows)} GPUs visible, {gpus} required"
    return None


def gpu_query(*extra):
    return ["nvidia-smi", f"--query-gpu={','.join(GPU_STATE_FIELDS)}",
            "--format=csv,noheader,nounits", *extra]


def gpu_rows(text):
    return [dict(zip(GPU_STATE_FIELDS, (field.strip() for field in line.split(","))))
            for line in (text or "").splitlines() if line.count(",") == len(GPU_STATE_FIELDS) - 1]


def load_environment():
    """Extra env.json fields for plans that run the fixed load."""
    return {"cpu_cores_affinity": len(os.sched_getaffinity(0)),
            "gpu_state": gpu_rows(probe(*gpu_query())), "load": []}


def run_load(entry, out, log, timeout):
    """Run one fixed-load job while sampling GPU 0 once per second."""
    samples = log.with_suffix(".gpu.log")
    sampler = None
    with samples.open("w") as stream:
        try:
            sampler = subprocess.Popen(gpu_query("-i", "0", "-l", "1"), stdout=stream,
                                       stderr=subprocess.DEVNULL)
        except OSError as error:
            print(f"GPU sampling unavailable: {error}", flush=True)
        try:
            rc = run_command([*entry["cmd"], "--out", str(out)], log, timeout)
        finally:
            if sampler is not None:
                sampler.kill()
                sampler.wait()
    return rc, gpu_rows(samples.read_text())


def load_record(row, result, samples):
    try:
        timing = json.loads(result.read_text())["timing"]
    except (OSError, ValueError, KeyError):
        timing = {}
    return {**row, "time": time.time(), "ms_per_step": timing.get("ms_per_step"),
            "compile_s": timing.get("compile_s"), "gpu_samples": samples}


def rank_profile(result):
    """Regroup dp.py --profile segments per rank into computation and all_reduce.

    The all_reduce segment holds both the wait for slower ranks and the transfer;
    dp.py does not time them apart. Excess over the fastest rank is only a hint.
    """
    segments = result["timing"]["segments_ms"]["per_rank"]
    fastest = min(row["allreduce"] for row in segments)
    ranks = [{"rank": rank,
              "compute_ms": sum(value for key, value in row.items() if key != "allreduce"),
              "allreduce_ms": row["allreduce"],
              "allreduce_excess_ms": row["allreduce"] - fastest,
              "segments_ms": row}
             for rank, row in enumerate(segments)]
    timing = {key: result["timing"].get(key) for key in (
        "ms_per_step", "frame_interval_s", "load_s", "load_wait_s", "upload_s", "decode_s",
        "exchange_s")}
    return {"ranks": ranks, "timing_max_over_ranks": timing}


def prepare(entry, local, frames_cap):
    cmd = [sys.executable, *entry["cmd"][1:]]
    result = entry["out"]
    if local:
        cmd[cmd.index("--devices") + 1] = ",".join(["0"] * entry["gpus"])
        if "--backend" in cmd:
            cmd[cmd.index("--backend") + 1] = "gloo"
    if frames_cap is not None:
        index = cmd.index("--frames") + 1
        old_frames = int(cmd[index])
        new_frames = min(old_frames, frames_cap)
        cmd[index] = str(new_frames)
        suffix = f"_{old_frames}_{entry['id']}.json"
        result = result.removesuffix(suffix) + f"_{new_frames}_{entry['id']}.json"
    return {**entry, "cmd": cmd, "out": result}


def run_command(cmd, log, timeout):
    with log.open("w") as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        try:
            process = subprocess.Popen(cmd, cwd=EXPERIMENTS, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            print(error, file=stream)
            return 126
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT after {timeout} seconds", file=stream)
            return 124
        finally:
            # The launcher, ranks and their compiler subprocesses share this group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def artifact_dir(out, seq):
    return out if seq == SEQ else out / seq


def archive(out, name, gpus, *, seq=SEQ):
    out = artifact_dir(out, seq)
    destination = out / f"results_{name}_{gpus}gpu.tar.gz"
    temporary = destination.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz") as bundle:
        for path in sorted(out.rglob("*")):
            relative = path.relative_to(out)
            if seq == SEQ and relative.parts[0] in SEQUENCES[1:]:
                continue
            if any(part.startswith(".") for part in relative.parts):
                continue
            if path.is_file() and path.suffix in (".json", ".jsonl", ".log"):
                bundle.add(path, arcname=str(relative))
    temporary.replace(destination)


def run(entries, out, name, gpus, budget_s=None, checkpoint=None, *, seq=SEQ):
    started = time.monotonic()
    artifacts = artifact_dir(out, seq)
    logs = artifacts / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with_load = any(entry.get("every_launch") for entry in entries)
    env = environment()
    if with_load:
        env.update(load_environment())
    write_json(artifacts / "env.json", env)
    # A launch with nothing left to measure does not repeat the fixed load either.
    pending = any(not (out / entry["out"]).is_file() for entry in entries
                  if not entry.get("every_launch"))
    status = []
    failed = stopped = False
    for index, entry in enumerate(entries):
        job_id = entry["id"]
        result = out / entry["out"]
        is_load = entry.get("every_launch", False)
        # The last load is reserved in the budget and still runs after a stop.
        reserve = 0 if is_load else sum(later["est_s"] for later in entries[index + 1:]
                                        if later.get("every_launch"))
        rerun = is_load and pending
        if stopped and not is_load:
            exists = result.is_file()
            status.append(dict(id=job_id, rc=0 if exists else None, seconds=0,
                               skipped=True, reason="existing" if exists else "budget"))
            continue
        if result.is_file() and not rerun:
            row = dict(id=job_id, rc=0, seconds=0, skipped=True)
        elif is_load and not pending:
            row = dict(id=job_id, rc=0, seconds=0, skipped=True, reason="nothing pending")
        elif budget_s is not None and \
                time.monotonic() - started + entry["est_s"] + reserve > budget_s:
            print(f"BUDGET_STOP before {job_id}", flush=True)
            stopped = True
            exists = result.is_file()
            status.append(dict(id=job_id, rc=0 if exists else None, seconds=0,
                               skipped=True, reason="existing" if exists else "budget"))
            continue
        else:
            job_started = time.monotonic()
            timeout = max(300, 3 * entry["est_s"])
            log = logs / f"{job_id}.log"
            if is_load:
                result.unlink(missing_ok=True)
                rc, samples = run_load(entry, out, log, timeout)
            else:
                rc = run_command([*entry["cmd"], "--out", str(out)], log, timeout)
            if rc == 0 and not result.is_file():
                with log.open("a") as stream:
                    print(f"Missing result: {result}", file=stream)
                rc = 1
            if rc != 0:
                result.unlink(missing_ok=True)
                failed = True
            row = dict(id=job_id, rc=rc, seconds=round(time.monotonic() - job_started, 3),
                       skipped=False)
            if is_load:
                # env.json keeps this launch; load.jsonl keeps every launch.
                record = load_record(row, result, samples)
                env["load"].append(record)
                write_json(artifacts / "env.json", env)
                with (artifacts / "load.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            elif rc == 0 and "--profile" in entry["cmd"] and with_load:
                write_json(artifacts / f"profile_{job_id}.json",
                           rank_profile(json.loads(result.read_text())))
        status.append(row)
        write_json(artifacts / "status.json", status)
        print(f"{job_id} rc={row['rc']} seconds={row['seconds']} skipped={row['skipped']}",
              flush=True)
        if checkpoint is not None and not row["skipped"]:
            checkpoint()
    write_json(artifacts / "status.json", status)
    archive(out, name, gpus, seq=seq)
    return int(failed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, choices=PLANS)
    parser.add_argument("--seq", default=SEQ, choices=SEQUENCES)
    parser.add_argument("--gpus", required=True, type=int)
    parser.add_argument("--gpu-counts", help="comma-separated job GPU counts to include")
    parser.add_argument("--out", type=Path, help="required unless --dry-run")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", help="select entries by ID prefix, such as C-seq-; "
                        "comma-separated prefixes select any match, such as CT-w8,Q-p8")
    parser.add_argument("--budget-s", type=int)
    parser.add_argument(LOCAL_TEST_FLAG, dest="allow_gpu_mismatch", action="store_true",
                        help="skip the p0 GPU model check; local rehearsals only")
    args = parser.parse_args(argv)
    if args.gpus < 1 or (args.budget_s is not None and args.budget_s < 0):
        parser.error("--gpus must be positive and --budget-s must be nonnegative")
    if args.out is None:
        if not args.dry_run:
            parser.error("--out is required unless --dry-run")
        args.out = Path("OUT")  # placeholder in the printed commands; nothing is written
    if args.allow_gpu_mismatch and not args.local:
        parser.error(f"{LOCAL_TEST_FLAG} requires --local")
    try:
        counts = {int(count) for count in args.gpu_counts.split(",")} if args.gpu_counts else None
        if args.gpu_counts is not None and (not counts or min(counts) < 1):
            raise ValueError
    except ValueError:
        parser.error("--gpu-counts must be a comma-separated list of positive integers")
    planned = plan(args.plan, args.gpus, args.seq)
    prefixes = None
    if args.only is not None:
        prefixes = tuple(p.strip() for p in args.only.split(",") if p.strip())
        if not prefixes:
            parser.error("--only needs at least one non-empty prefix")
    selected = {
        entry["id"] for entry in planned
        if not entry.get("every_launch")
        and (counts is None or entry["gpus"] in counts)
        and (prefixes is None or entry["id"].startswith(prefixes))
    }
    if not selected:
        parser.error("no entries match the selection")
    entries = [entry for entry in planned if entry["id"] in selected or entry.get("every_launch")]
    if args.plan == "tgt":
        entries = with_warmup(entries)
    try:
        raw_cap = os.environ.get("BENCH_FRAMES_CAP")
        frames_cap = int(raw_cap) if raw_cap is not None else None
        if frames_cap is not None and frames_cap < 1:
            raise ValueError
    except ValueError:
        parser.error("BENCH_FRAMES_CAP must be a positive integer")
    return args, [prepare(entry, args.local, frames_cap) for entry in entries]


def main(argv=None, checkpoint=None):
    args, entries = parse_args(argv)
    out = args.out.resolve()
    if args.dry_run:
        for entry in entries:
            command = shlex.join([*entry["cmd"], "--out", str(out)])
            basis = f" basis={entry['basis']}" if "basis" in entry else ""
            print(f"{entry['id']} gpus={entry['gpus']} est_s={entry['est_s']}{basis} {command}")
        total = sum(entry["est_s"] for entry in entries)
        print(f"TOTAL est_s={total} minutes={total / 60:.3f} "
              f"GPU hours={total * args.gpus / 3600:.3f}")
        if args.plan in P0_PLANS:
            card_s = total * args.gpus
            gpu = card_s * USD_A100_80GB_S
            cpu = card_s * CORES_PER_GPU * USD_CORE_S
            memory = card_s * GIB_PER_GPU * USD_GIB_S
            print(f"COST function=p0g{args.gpus} seq={args.seq} gpu_usd={gpu:.2f} "
                  f"cpu_usd={cpu:.2f} memory_usd={memory:.2f} total_usd={gpu + cpu + memory:.2f}")
        return 0

    sequence = out / args.seq
    sequence.mkdir(parents=True, exist_ok=True)
    if args.plan in P0_PLANS and not args.allow_gpu_mismatch:
        # Refuse before any job: numbers from another GPU model are unusable.
        problem = gpu_problem(probe("nvidia-smi", "--query-gpu=index,name,memory.total",
                                    "--format=csv,noheader,nounits"), args.gpus)
        if problem:
            artifacts = artifact_dir(out, args.seq)
            write_json(artifacts / "status.json", [dict(
                id="gpu-check", rc=GPU_CHECK_RC, seconds=0, skipped=False, error=problem)])
            archive(out, args.plan, args.gpus, seq=args.seq)
            print(f"GPU_CHECK_FAILED: {problem}", flush=True)
            return GPU_CHECK_RC
    source = EXPERIMENTS / "g0" / "out" / args.seq / "frame0.pt"
    target = sequence / "frame0.pt"
    if source.is_file() and not target.exists():
        target.unlink(missing_ok=True)
        target.symlink_to(source.resolve())
    return run(entries, out, args.plan, args.gpus, args.budget_s, checkpoint, seq=args.seq)


def terminate(signum, _):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
