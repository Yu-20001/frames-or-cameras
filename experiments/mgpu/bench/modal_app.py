"""Run from the repository root after authorizing Modal usage.

    modal volume create ppfinal-data
    modal volume put ppfinal-data experiments/g0/data/data/basketball /data/basketball
    modal volume put ppfinal-data experiments/g0/out/basketball/frame0.pt /frame0.pt
    modal run --detach experiments/mgpu/bench/modal_app.py::smoke2 --plan smoke --run-name trial
    modal volume get ppfinal-data /out/smoke2-trial/results_smoke_2gpu.tar.gz results_smoke_2gpu.tar.gz

Estimates from run_matrix.py --dry-run and the recorded A100-40GB price:

    smoke2: 135 * 2 GPU seconds * $0.000583 = $0.16
    bench2: (4151 + 120) * 2 GPU seconds * $0.000583 = $4.98
    bench4: (1489 + 120) * 4 GPU seconds * $0.000583 = $3.75
    bench8: (1468 + 120) * 8 GPU seconds * $0.000583 = $7.41

Each full benchmark estimate includes one 120-second calibration. The bench2
and bench8 selections exceed their timeouts when run as a single launch.
CPU and memory add seconds * GPU count * (4 * $0.0000131 + 24 * $0.00000222).
"""

from math import ceil
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys
import time

import modal

# Adjust allocations here after checking host memory and CPU requirements.
CPU_PER_GPU = 4
MEMORY_MIB_PER_GPU = 24 * 1024
SMOKE2_TIMEOUT = 20 * 60
BENCH2_TIMEOUT = 60 * 60
BENCH4_TIMEOUT = 30 * 60
BENCH8_TIMEOUT = 20 * 60
P0G1_TIMEOUT = 25 * 60
P0G4_TIMEOUT = 30 * 60
P0G8_TIMEOUT = 40 * 60
P0G8S_TIMEOUT = P0G8_TIMEOUT
FINISH_RESERVE_S = 120
MAX_LAUNCHES = 2
SEQ = "basketball"
VOLUME_NAME = "ppfinal-data"
VOLUME_PATH = Path("/bench-data")
REMOTE_EXPERIMENTS = Path("/workspace/experiments")
LOCAL_EXPERIMENTS = Path(__file__).resolve().parents[2] if modal.is_local() else REMOTE_EXPERIMENTS
RASTERIZER = "diff-gaussian-rasterization-w-depth"
SOURCE_IGNORE = [
    "**/.git", "**/.git/**", "**/build", "**/build/**", "**/__pycache__",
    "**/*.pyc", "**/*.so", "**/*.egg-info", "**/*.egg-info/**",
]

app = modal.App("ppfinal-mgpu-bench")
volume = modal.Volume.from_name(VOLUME_NAME)

# VERIFY: Python injection and uv_pip_install index_url on the installed SDK.
# https://modal.com/docs/reference/modal.Image
image = (
    modal.Image.from_registry("".join(("nvidia/cuda:12.8.1-devel-ubun", "tu22.04")),
                              add_python="3.12")
    .apt_install(
        "build-essential", "libgl1", "libglib2.0-0", "ninja-build",
        "libegl1", "libx11-6", "libudev1", "libusb-1.0-0", "libidn2-0", "libgomp1",
    )
    .uv_pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("numpy", "pillow", "tqdm", "open3d", "setuptools", "wheel")
)

third_party = LOCAL_EXPERIMENTS / "g0" / "third_party"
remote_third_party = REMOTE_EXPERIMENTS / "g0" / "third_party"
# VERIFY: build-time copy and ignore patterns for the local source directories.
# https://modal.com/docs/reference/modal.Image
image = (
    image.add_local_dir(third_party / RASTERIZER, str(remote_third_party / RASTERIZER),
                        copy=True, ignore=SOURCE_IGNORE)
    .add_local_dir(third_party / "Dynamic3DGaussians", str(remote_third_party / "Dynamic3DGaussians"),
                   copy=True, ignore=SOURCE_IGNORE)
    .run_commands(
        f"cd {remote_third_party / RASTERIZER} && "
        "header=cuda_rasterizer/rasterizer_impl.h && "
        "{ grep -q '<cstdint>' \"$header\" || "
        "sed -i 's/#include <iostream>/#include <cstdint>\\n#include <iostream>/' \"$header\"; } && "
        "CC=gcc CXX=g++ LDSHARED='g++ -shared' LDCXXSHARED='g++ -shared' "
        "TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 python setup.py build_ext --inplace"
    )
    .run_commands(
        f'PYTHONPATH="{remote_third_party / "Dynamic3DGaussians"}:{remote_third_party / RASTERIZER}" '
        "python -c 'import torch, torch.distributed, numpy, PIL.Image, tqdm, open3d, "
        "diff_gaussian_rasterization, diff_gaussian_rasterization._C, helpers, external, train'"
    )
    .add_local_file(LOCAL_EXPERIMENTS / "g0" / "g0.py", str(REMOTE_EXPERIMENTS / "g0" / "g0.py"))
    .add_local_dir(LOCAL_EXPERIMENTS / "mgpu", str(REMOTE_EXPERIMENTS / "mgpu"),
                   ignore=[*SOURCE_IGNORE, "out", "out/**", "results", "results/**"])
)


def run_matrix(args, checkpoint):
    runner = '''
import signal
import sys
from mgpu.bench import run_matrix

def checkpoint():
    print("BENCH_VOLUME_CHECKPOINT", flush=True)
    if sys.stdin.readline().strip() != "ok":
        raise RuntimeError("Volume commit was not acknowledged")

signal.signal(signal.SIGTERM, run_matrix.terminate)
raise SystemExit(run_matrix.main(sys.argv[1:], checkpoint=checkpoint))
'''
    command = [sys.executable, "-c", runner, *args]
    with subprocess.Popen(command, cwd=REMOTE_EXPERIMENTS, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        for line in child.stdout:
            if line.rstrip() == "BENCH_VOLUME_CHECKPOINT":
                checkpoint()
                child.stdin.write("ok\n")
                child.stdin.flush()
            else:
                print(line, end="", flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)


def run_benchmark(name, gpus, gpu_counts, timeout, plan, budget_s, only, run_name, seq=SEQ):
    started = time.monotonic()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("run-name must contain letters, digits, hyphens or underscores")
    if name.startswith("p0"):
        # The p0 plans carry their own fixed-load jobs instead of the calibration run.
        allowed_plans = ("p0", "p0prof", "tgt") if name == "p0g8" else ("p0", "tgt")
    else:
        allowed_plans = ("full", "second", "repeat") if gpu_counts else ("smoke",)
    if plan not in allowed_plans:
        raise ValueError(f"use one of {allowed_plans} with {name}")
    if not 0 <= budget_s <= timeout - FINISH_RESERVE_S:
        raise ValueError("budget-s must leave at least 120 seconds before the function timeout")

    sys.path.insert(0, str(REMOTE_EXPERIMENTS.parent))
    from experiments.mgpu.bench.matrix import plan as matrix_plan
    from experiments.mgpu.bench.run_matrix import artifact_dir, parse_args, record_launch

    out = VOLUME_PATH / "out" / f"{name}-{run_name}"
    seq_args = [] if seq == SEQ else ["--seq", seq]
    args = ["--plan", plan, "--gpus", str(gpus), "--out", str(out), *seq_args]
    if gpu_counts:
        args.extend(["--gpu-counts", gpu_counts])
    if only:
        args.extend(["--only", only])
    parse_args(args)
    artifacts = artifact_dir(out, seq)

    # VERIFY: reload before reading the counter, then commit each increment.
    # https://modal.com/docs/reference/modal.Volume
    volume.reload()
    artifacts.mkdir(parents=True, exist_ok=True)
    attempt, allowed = record_launch(artifacts / "launch.json", MAX_LAUNCHES)
    volume.commit()
    if not allowed:
        print(f"LAUNCH_LIMIT {name}-{run_name} attempt={attempt} limit={MAX_LAUNCHES}")
        return

    g0 = REMOTE_EXPERIMENTS / "g0"
    data = g0 / "data" / "data" / seq
    checkpoint = g0 / "out" / seq / "frame0.pt"
    volume_data = VOLUME_PATH / "data" / seq
    checkpoint_name = "frame0.pt" if seq == SEQ else f"frame0_{seq}.pt"
    volume_checkpoint = VOLUME_PATH / checkpoint_name
    if not (volume_data / "train_meta.json").is_file():
        raise FileNotFoundError(f"upload the {seq} data directory to /data/{seq}")
    if not volume_checkpoint.is_file():
        raise FileNotFoundError(f"upload the {seq} checkpoint to /{checkpoint_name}")
    for path, source in ((data, volume_data), (checkpoint, volume_checkpoint)):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.symlink_to(source)

    def remaining_budget():
        return str(max(0, budget_s - ceil(time.monotonic() - started)))

    attempt_dir = artifacts / "calibration" / f"attempt-{attempt}"
    if gpu_counts:
        try:
            run_matrix(["--plan", "calib", "--gpus", str(gpus), "--out", str(attempt_dir),
                        "--budget-s", remaining_budget(), *seq_args], volume.commit)
        finally:
            volume.commit()
        if not (attempt_dir / matrix_plan("calib", gpus, seq)[0]["out"]).is_file():
            return

    def save_progress():
        if gpu_counts:
            for filename in ("status.json", "env.json"):
                path = artifacts / filename
                if path.is_file():
                    copyfile(path, attempt_dir / f"matrix_{filename}")
        volume.commit()

    try:
        run_matrix([*args, "--budget-s", remaining_budget()], save_progress)
    finally:
        save_progress()


# VERIFY: availability and exact multi-GPU selector for A100-40GB.
# https://modal.com/docs/guide/gpu
# VERIFY: container limits and zero retries for each function.
# https://modal.com/docs/reference/modal.App
@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:2",
              cpu=2 * CPU_PER_GPU, memory=2 * MEMORY_MIB_PER_GPU, timeout=SMOKE2_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def smoke2(plan: str = "smoke", budget_s: int = SMOKE2_TIMEOUT - FINISH_RESERVE_S,
           only: str = "", run_name: str = "trial", seq: str = SEQ):
    run_benchmark("smoke2", 2, None, SMOKE2_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:2",
              cpu=2 * CPU_PER_GPU, memory=2 * MEMORY_MIB_PER_GPU, timeout=BENCH2_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def bench2(plan: str = "full", budget_s: int = BENCH2_TIMEOUT - FINISH_RESERVE_S,
           only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("bench2", 2, "1,2", BENCH2_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:4",
              cpu=4 * CPU_PER_GPU, memory=4 * MEMORY_MIB_PER_GPU, timeout=BENCH4_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def bench4(plan: str = "full", budget_s: int = BENCH4_TIMEOUT - FINISH_RESERVE_S,
           only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("bench4", 4, "4", BENCH4_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:8",
              cpu=8 * CPU_PER_GPU, memory=8 * MEMORY_MIB_PER_GPU, timeout=BENCH8_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def bench8(plan: str = "full", budget_s: int = BENCH8_TIMEOUT - FINISH_RESERVE_S,
           only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("bench8", 8, "8", BENCH8_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-80GB:1",
              cpu=1 * CPU_PER_GPU, memory=1 * MEMORY_MIB_PER_GPU, timeout=P0G1_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def p0g1(plan: str = "p0", budget_s: int = P0G1_TIMEOUT - FINISH_RESERVE_S,
         only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("p0g1", 1, None, P0G1_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-80GB:4",
              cpu=4 * CPU_PER_GPU, memory=4 * MEMORY_MIB_PER_GPU, timeout=P0G4_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def p0g4(plan: str = "p0", budget_s: int = P0G4_TIMEOUT - FINISH_RESERVE_S,
         only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("p0g4", 4, None, P0G4_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-80GB:8",
              cpu=8 * CPU_PER_GPU, memory=8 * MEMORY_MIB_PER_GPU, timeout=P0G8_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def p0g8(plan: str = "p0", budget_s: int = P0G8_TIMEOUT - FINISH_RESERVE_S,
         only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("p0g8", 8, None, P0G8_TIMEOUT, plan, budget_s, only, run_name, seq)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:8",
              cpu=8 * CPU_PER_GPU, memory=8 * MEMORY_MIB_PER_GPU, timeout=P0G8S_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def p0g8s(plan: str = "p0", budget_s: int = P0G8S_TIMEOUT - FINISH_RESERVE_S,
          only: str = "", run_name: str = "main", seq: str = SEQ):
    run_benchmark("p0g8s", 8, None, P0G8S_TIMEOUT, plan, budget_s, only, run_name, seq)
