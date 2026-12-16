"""TaoGS camera-split measurements on Modal (see README.md; every launch needs the user's approval).

Functions: taogs_smoke (2 GPUs), taogs_p1, taogs_p2, taogs_p4, taogs_p8. Each runs its cells of the
matrix with ../mgpu_appearance.py and writes results to the Volume under /taogs/out/<function>-<run>/.
`python modal_taogs.py` only prints the matrix with time and cost estimates; it launches nothing.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

import modal

# ---- layout -------------------------------------------------------------------------------------------------
VOLUME_NAME = "ppfinal-data"             # shared Volume; everything of TaoGS stays under /taogs
VOLUME_PATH = Path("/bench-data")
VOLUME_ROOT = VOLUME_PATH / "taogs"      # prepared_160/, base/, out/
REMOTE = Path("/workspace")
REMOTE_TAOGS = REMOTE / "taogs_pinned"
LOCAL_EXPERIMENTS = Path(__file__).resolve().parents[2] if modal.is_local() else REMOTE / "experiments"
LOCAL_TAOGS = LOCAL_EXPERIMENTS / "taogs" / "third_party" / "TaoGS" if modal.is_local() else REMOTE_TAOGS
EXTENSIONS = ("simple-knn", "diff-gaussian-rasterization-taming", "fused-ssim")

# ---- matrix and estimates -----------------------------------------------------------------------------------
STEPS_BASE = 10000       # N = STEPS_BASE / P: images per frame as in the base run
FRAMES = 6               # sequence frames 160-165: frame 160 from the base run, 5 trained
PROFILE_FRAMES = 3       # 2 trained frames with the per-step time breakdown
PROFILE_STEPS = 500
SMOKE_FRAMES, SMOKE_STEPS = 2, 100
# Assumed, NOT measured on A100 (local RTX 5070 Ti, one rank: about 11 ms/step); the smoke run and the
# profile cells give the real values before the long cells start.
MS_PER_STEP = {1: 18, 2: 25, 4: 25, 8: 25}
CELL_STARTUP_S = 60      # process start, TaoGS import, first copy of the checkpoints
FRAME_OVERHEAD_S = 20    # rebuild the start state, load 77 cameras, save
SETUP_S = 60             # copy the frames from the Volume to local disk
FINISH_RESERVE_S = 120
MAX_LAUNCHES = 2
SYNC_EVERY_S = 60

CPU_PER_GPU = 4
MEMORY_MIB_PER_GPU = 24 * 1024
# A100-40GB price used in experiments/mgpu/bench/README.md, per GPU-second
USD_PER_GPU_S = 0.000583
USD_PER_GPU_S_ALL = USD_PER_GPU_S + CPU_PER_GPU * 0.0000131 + 24 * 0.00000222

TAOGS_SMOKE_TIMEOUT = 15 * 60
TAOGS_P1_TIMEOUT = 35 * 60
TAOGS_P2_TIMEOUT = 45 * 60
TAOGS_P4_TIMEOUT = 35 * 60
TAOGS_P8_TIMEOUT = 20 * 60
FUNCTIONS = {  # name: (GPUs, timeout)
    "taogs_smoke": (2, TAOGS_SMOKE_TIMEOUT), "taogs_p1": (1, TAOGS_P1_TIMEOUT),
    "taogs_p2": (2, TAOGS_P2_TIMEOUT), "taogs_p4": (4, TAOGS_P4_TIMEOUT), "taogs_p8": (8, TAOGS_P8_TIMEOUT),
}


def cell(ranks, reg, frames, steps, profile):
    kind = "prof" if profile else "run"
    seconds = CELL_STARTUP_S + (frames - 1) * (steps * MS_PER_STEP[ranks] / 1000 + FRAME_OVERHEAD_S)
    return dict(id=f"T-{kind}-p{ranks}-{reg}-N{steps}-K{frames}", ranks=ranks, reg=reg, frames=frames,
                steps=steps, profile=profile, est_s=round(seconds))


def matrix(function):
    """The cells of one function, cheapest first (profiled cells show the real step time early)."""
    if function == "taogs_smoke":
        return [cell(2, reg, SMOKE_FRAMES, SMOKE_STEPS, True) for reg in ("replicate", "shard")]
    ranks = FUNCTIONS[function][0]
    regs = ("replicate",) if ranks == 1 else ("replicate", "shard")  # one shard is the full regulariser
    return ([cell(ranks, reg, PROFILE_FRAMES, PROFILE_STEPS, True) for reg in regs]
            + [cell(ranks, reg, FRAMES, STEPS_BASE // ranks, False) for reg in regs])


def estimate(function):
    """(estimated seconds, estimated US$) of one launch, image build excluded."""
    seconds = SETUP_S + sum(c["est_s"] for c in matrix(function))
    return seconds, seconds * FUNCTIONS[function][0] * USD_PER_GPU_S_ALL


# ---- image --------------------------------------------------------------------------------------------------
# `uv pip freeze` of TaoGS/.venv (Python 3.10; the image runs 3.11) without torch, torchvision,
# the NVIDIA wheels they pull in, pip, triton and the three local extensions.
REQUIREMENTS = """
absl-py==2.5.1 addict==2.4.0 annotated-types==0.8.0 asttokens==3.0.2 attrs==26.1.0 blinker==1.9.0
certifi==2026.7.22 charset-normalizer==3.5.2 click==8.5.0 cloudpickle==3.1.2 comm==0.2.3
configargparse==1.8.0 contourpy==1.3.2 cycler==0.12.1 dash==4.4.1 decorator==5.3.1 einops==0.8.1
exceptiongroup==1.3.1 executing==2.2.1 fastjsonschema==2.22.2 filelock==3.32.3 flask==3.1.3
fonttools==4.65.0 fsspec==2026.7.0 grpcio==1.84.0 idna==3.20 imageio==2.37.0 imageio-ffmpeg==0.6.0
importlib-metadata==9.0.1 ipython==8.39.0 ipywidgets==8.1.9 itsdangerous==2.2.0 janus==2.0.0 jedi==0.20.0
jinja2==3.1.6 joblib==1.6.0 jsonschema==4.26.0 jsonschema-specifications==2025.9.1 jupyter-core==5.9.1
jupyterlab-widgets==3.0.17 kiwisolver==1.5.1 kornia==0.8.1 kornia-rs==0.2.0 markdown==3.10.3
markdown-it-py==4.2.0 markupsafe==3.0.3 matplotlib==3.10.5 matplotlib-inline==0.2.2 mdurl==0.1.2
mpmath==1.3.0 narwhals==2.27.1 natsort==8.4.0 nbformat==5.11.1 nest-asyncio==1.6.0 networkx==3.4.2
ninja==1.13.0 numpy==1.26.4 open3d==0.19.0 opencv-python==4.11.0.86 packaging==25.0 pandas==2.3.3
parso==0.8.7 pexpect==4.9.0 pillow==11.1.0 platformdirs==4.12.4 plotly==7.1.0 plyfile==1.1.2
prompt-toolkit==3.0.53 protobuf==7.36.2 ptyprocess==0.7.0 pure-eval==0.2.4 pycolmap==4.2.1 pydantic==2.14.0
pydantic-core==2.50.0 pygments==2.21.0 pyparsing==3.3.3 pyquaternion==0.9.9 python-dateutil==2.9.0.post0
pytz==2026.5 pyyaml==6.0.3 referencing==0.37.0 requests==2.34.2 retrying==1.4.2 rich==14.1.0
rpds-py==0.30.0 scikit-learn==1.7.1 scipy==1.15.3 setuptools==78.1.1 six==1.17.0 stack-data==0.6.3
sympy==1.14.0 tensorboard==2.20.0 tensorboard-data-server==0.7.2 threadpoolctl==3.7.0 tqdm==4.67.1
traitlets==5.16.1 trimesh==4.7.4 typing-extensions==4.16.0 typing-inspection==0.4.4 tzdata==2026.5
urllib3==2.8.0 wcwidth==0.9.2 werkzeug==3.1.9 wheel==0.45.1 widgetsnbextension==4.0.16 zipp==4.1.1
""".split()
IGNORE = ["**/.git", "**/.git/**", "**/build", "**/build/**", "**/__pycache__", "**/__pycache__/**",
          "**/*.pyc", "**/*.so", "**/*.egg-info", "**/*.egg-info/**"]
TAOGS_IGNORE = IGNORE + [
    name + suffix for name in (".venv", ".cache", "data", "original_paper", "presentation", "env.local.sh",
                               "third_party/co-tracker", "third_party/BackgroundMattingV2")
    for suffix in ("", "/**")]

app = modal.App("ppfinal-taogs-bench")
volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.from_registry("".join(("nvidia/cuda:12.8.1-devel-ubun", "tu22.04")), add_python="3.11")
    .apt_install("build-essential", "libgl1", "libglib2.0-0", "ninja-build",
                 "libegl1", "libx11-6", "libudev1", "libusb-1.0-0", "libidn2-0", "libgomp1")
    .uv_pip_install("torch==2.7.1", "torchvision==0.22.1",
                    index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install(*REQUIREMENTS)
    .add_local_dir(LOCAL_TAOGS, str(REMOTE_TAOGS), copy=True, ignore=TAOGS_IGNORE)
    # as scripts/install_extensions.sh, for the A100 (compute capability 8.0)
    .run_commands(*[
        f"cd {REMOTE_TAOGS} && CC=gcc CXX=g++ LDSHARED='g++ -shared' LDCXXSHARED='g++ -shared' "
        f"TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps "
        f"./third_party/{name}" for name in EXTENSIONS])
    # build-time checks, so that a bad image fails before any GPU is billed
    .run_commands(
        f"cd {REMOTE_TAOGS} && PYTHONDONTWRITEBYTECODE=1 python -c 'import sys; sys.path.insert(0, \".\"); "
        "import torch, torch.distributed, open3d, diff_gaussian_rasterization._C, simple_knn._C, "
        "fused_ssim, scene, gaussian_renderer, train'",
        "for so in $(python -c 'import site, glob; r = site.getsitepackages()[0]; "
        "print(*glob.glob(r + \"/diff_gaussian_rasterization/_C*.so\"), *glob.glob(r + \"/simple_knn/_C*.so\"), "
        "*glob.glob(r + \"/fused_ssim_cuda*.so\"))'); do echo $so; cuobjdump --list-elf $so | grep -q sm_80 "
        "|| exit 1; done",
    )
    .add_local_file(LOCAL_EXPERIMENTS / "taogs" / "mgpu_appearance.py",
                    str(REMOTE / "experiments" / "taogs" / "mgpu_appearance.py"))
    .add_local_file(LOCAL_EXPERIMENTS / "mgpu" / "__init__.py", str(REMOTE / "experiments" / "mgpu" / "__init__.py"))
    .add_local_file(LOCAL_EXPERIMENTS / "mgpu" / "dp.py", str(REMOTE / "experiments" / "mgpu" / "dp.py"))
)


# ---- run ----------------------------------------------------------------------------------------------------
def prepare_data(work):
    """Copy what appearance training reads from the Volume to local disk, in the local layout."""
    source = VOLUME_ROOT / "prepared_160"
    prepared, base = work / "prepared", work / "base"
    required = [source / "train_src" / "transforms.json", source / "image_white" / "points3d.ply",
                VOLUME_ROOT / "base" / "appearance" / "ckt" / "point_cloud_0.ply"]
    for t in range(FRAMES):
        required += [source / "image_white" / str(t), VOLUME_ROOT / "base" / "motion" / "track" / "ckt" /
                     f"point_cloud_{t}.ply"]
    required += [VOLUME_ROOT / "base" / "motion" / "track" / "aval_indices" / f"aval_indices_{t}.npy"
                 for t in range(1, FRAMES)]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"upload first (see README.md): {missing[:5]}")
    (prepared / "train_src").mkdir(parents=True)
    shutil.copyfile(source / "train_src" / "transforms.json", prepared / "train_src" / "transforms.json")
    shutil.copyfile(source / "image_white" / "points3d.ply", prepared / "train_src" / "points3d.ply")
    for t in range(FRAMES):
        shutil.copytree(source / "image_white" / str(t), prepared / "train_src" / str(t))
    shutil.copytree(VOLUME_ROOT / "base" / "motion", base / "motion",
                    ignore=shutil.ignore_patterns("cpc", "graph_*", "topo", "edgs_init", "point_cloud"))
    (base / "appearance" / "ckt").mkdir(parents=True)
    shutil.copyfile(VOLUME_ROOT / "base" / "appearance" / "ckt" / "point_cloud_0.ply",
                    base / "appearance" / "ckt" / "point_cloud_0.ply")
    return base, prepared


def sync_results(local, remote):
    """Copy new or changed finished files (checkpoints, json, logs) of a cell to the Volume."""
    for path in local.rglob("*"):
        relative = path.relative_to(local)
        if not path.is_file() or path.suffix == ".tmp" or "cpc" in relative.parts:
            continue
        target = remote / relative
        stat = path.stat()
        if target.exists() and target.stat().st_size == stat.st_size and target.stat().st_mtime >= stat.st_mtime:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(path, partial)
        os.replace(partial, target)


def archive(out, gpus):
    """Small files of every cell in one download (checkpoints stay on the Volume)."""
    name = out / f"results_taogs_{gpus}gpu.tar.gz"
    with tarfile.open(name, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".log", ".diff"):
                tar.add(path, arcname=path.relative_to(out))


def record_launch(path):
    attempts = json.loads(path.read_text())["attempts"] + 1 if path.exists() else 1
    if attempts <= MAX_LAUNCHES:
        path.write_text(json.dumps(dict(attempts=attempts)))
    return attempts


def run_cell(item, base, prepared, local, remote, deadline):
    command = [sys.executable, str(REMOTE / "experiments" / "taogs" / "mgpu_appearance.py"),
               "--ranks", str(item["ranks"]), "--reg", item["reg"], "--frames", str(item["frames"]),
               "--n", str(item["steps"]), "--base", str(base), "--prepared", str(prepared), "--out", str(local)]
    if item["profile"]:
        command.append("--profile")
    environment = dict(os.environ, TAOGS_ROOT=str(REMOTE_TAOGS), PYTHONDONTWRITEBYTECODE="1",
                       PYTHONUNBUFFERED="1", NCCL_DEBUG="WARN")
    local.mkdir(parents=True, exist_ok=True)
    with open(local / "run.log", "a") as log:
        child = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        os.set_blocking(child.stdout.fileno(), False)
        synced = time.monotonic()
        try:
            while True:
                finished = child.poll() is not None
                chunk = child.stdout.read()
                if chunk:
                    text = chunk.decode(errors="replace")
                    log.write(text)
                    log.flush()
                    for line in re.split(r"[\r\n]+", text):  # keep progress bars out of the Modal log
                        if re.search(r"MGPU|CHECK_REPLICAS|NCCL|WARNING|Error|Traceback|out of memory", line):
                            print(line, flush=True)
                if finished and not chunk:
                    return child.returncode
                if time.monotonic() > deadline:
                    print(f"BUDGET_STOP {item['id']}: killed at the function's time budget", flush=True)
                    return None
                if time.monotonic() - synced > SYNC_EVERY_S:
                    synced = time.monotonic()
                    sync_results(local, remote)
                    volume.commit()
                if not chunk:
                    time.sleep(1)
        finally:
            if child.poll() is None:  # rank processes are in the child's process group
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            sync_results(local, remote)
            volume.commit()


def run_function(function, run_name, only):
    started = time.monotonic()
    gpus, timeout = FUNCTIONS[function]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("run-name must contain letters, digits, hyphens or underscores")
    cells = [c for c in matrix(function) if c["id"].startswith(only)]
    if not cells:
        raise ValueError(f"--only {only!r} selects no cell of {function}")
    out = VOLUME_ROOT / "out" / f"{function}-{run_name}"
    volume.reload()
    out.mkdir(parents=True, exist_ok=True)
    attempt = record_launch(out / "launch.json")
    volume.commit()
    if attempt > MAX_LAUNCHES:
        print(f"LAUNCH_LIMIT {function}-{run_name} attempt={attempt} limit={MAX_LAUNCHES}")
        return
    gpu_list = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.splitlines()
    topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    (out / "env.json").write_text(json.dumps(dict(gpus=gpu_list, topology=topology, cpus=os.cpu_count()), indent=1))
    work = Path(tempfile.gettempdir()) / "taogs-bench"
    shutil.rmtree(work, ignore_errors=True)
    base, prepared = prepare_data(work)
    deadline = started + timeout - FINISH_RESERVE_S
    status_path = out / "status.json"
    status = []
    try:
        for item in cells:
            remote = out / item["id"]
            local = work / "out" / item["id"]
            result = remote / "result.json"
            if result.exists() and json.loads(result.read_text())["complete"]:
                row = dict(id=item["id"], rc=0, seconds=0, skipped=True, reason="done")
            elif time.monotonic() + item["est_s"] > deadline:
                row = dict(id=item["id"], rc=None, seconds=0, skipped=True, reason="budget")
                print(f"BUDGET_STOP {item['id']}: estimate {item['est_s']}s does not fit", flush=True)
            else:
                if remote.exists():  # continue after the last finished frame
                    shutil.copytree(remote, local, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.part"))
                begin = time.monotonic()
                rc = run_cell(item, base, prepared, local, remote, deadline)
                row = dict(id=item["id"], rc=rc, seconds=round(time.monotonic() - begin), skipped=False)
                if rc != 0 and (local / "run.log").exists():
                    print("".join((local / "run.log").read_text(errors="replace")[-6000:]), flush=True)
            status.append(row)
            status_path.write_text(json.dumps(status, indent=1))
            volume.commit()
            print(f"{row['id']} rc={row['rc']} seconds={row['seconds']} skipped={row['skipped']}", flush=True)
            if row["rc"] not in (0, None):
                break  # the next cells would most likely fail the same way
    finally:
        archive(out, gpus)
        volume.commit()


# Written out one by one so that every function's GPU and limits are visible (and checkable) in the source.
@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:2",
              cpu=2 * CPU_PER_GPU, memory=2 * MEMORY_MIB_PER_GPU, timeout=TAOGS_SMOKE_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def taogs_smoke(run_name: str = "trial", only: str = ""):
    run_function("taogs_smoke", run_name, only)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:1",
              cpu=CPU_PER_GPU, memory=MEMORY_MIB_PER_GPU, timeout=TAOGS_P1_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def taogs_p1(run_name: str = "main", only: str = ""):
    run_function("taogs_p1", run_name, only)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:2",
              cpu=2 * CPU_PER_GPU, memory=2 * MEMORY_MIB_PER_GPU, timeout=TAOGS_P2_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def taogs_p2(run_name: str = "main", only: str = ""):
    run_function("taogs_p2", run_name, only)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:4",
              cpu=4 * CPU_PER_GPU, memory=4 * MEMORY_MIB_PER_GPU, timeout=TAOGS_P4_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def taogs_p4(run_name: str = "main", only: str = ""):
    run_function("taogs_p4", run_name, only)


@app.function(image=image, volumes={str(VOLUME_PATH): volume}, gpu="A100-40GB:8",
              cpu=8 * CPU_PER_GPU, memory=8 * MEMORY_MIB_PER_GPU, timeout=TAOGS_P8_TIMEOUT,
              max_containers=1, retries=0, min_containers=0)
def taogs_p8(run_name: str = "main", only: str = ""):
    run_function("taogs_p8", run_name, only)


if __name__ == "__main__":
    total_s = total_usd = 0
    for name, (gpus, timeout) in FUNCTIONS.items():
        seconds, usd = estimate(name)
        print(f"{name}: {gpus} GPU, timeout {timeout // 60} min, estimate {seconds / 60:.1f} min, "
              f"US${usd:.2f} (GPU only US${seconds * gpus * USD_PER_GPU_S:.2f}), "
              f"worst case US${timeout * gpus * USD_PER_GPU_S_ALL:.2f}")
        for item in matrix(name):
            usd_cell = item["est_s"] * gpus * USD_PER_GPU_S_ALL
            print(f"  {item['id']:36s} est {item['est_s'] / 60:5.1f} min  US${usd_cell:.2f}")
        if name != "taogs_smoke":
            total_s, total_usd = total_s + seconds, total_usd + usd
    smoke = estimate("taogs_smoke")
    print(f"matrix total (without smoke): {total_s / 60:.1f} min, US${total_usd:.2f}; "
          f"with smoke US${total_usd + smoke[1]:.2f}")
