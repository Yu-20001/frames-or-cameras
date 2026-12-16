# Frames or Cameras? Dividing GPUs in Per-Frame Dynamic Gaussian Splatting Training

Code and measurements for NTU-PP-MiniConf 2026, paper 31.
Chung-Yu Hsu, Kai-Hung Wang, Tzu-Huan Peng, Chia-Hsin Huang (National Taiwan University)

[Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians) fits each video frame starting from the previous one.
This repository trains one such sequence on several GPUs in three ways and compares them at fixed image quality.

| Split | Program | What the GPUs do |
|---|---|---|
| Camera | `experiments/mgpu/dp.py` | One frame at a time. Each GPU renders a different camera, computes its share of the temporal regularizer, and all GPUs sum their gradients. |
| Frame | `experiments/mgpu/handoff.py` | Each GPU trains its own frame for `N` steps. The next frame starts from a snapshot taken at step `L`. |
| Mixed | `experiments/mgpu/hybrid.py` | Groups of GPUs run the camera split; early handoff connects the groups. |

## Quick start

Requirements: Linux x86-64, an NVIDIA GPU with a driver that supports CUDA 12.x, conda or mamba, git, curl and unzip.
Allow about 15 GB of disk space. One GPU with 6 GB of free memory is enough for the smoke test.

```bash
bash scripts/setup.sh               # environment, third-party code, CUDA rasterizer, dataset
bash scripts/smoke_test.sh          # runs all three splits on one GPU; ends with SMOKE_OK
bash scripts/reproduce_figures.sh   # figures and tables from the saved measurements, CPU only
```

`setup.sh` detects the GPU architecture. To build for another GPU, set `TORCH_CUDA_ARCH_LIST` (8.0 for A100, 9.0 for H100).

To run the tests:

```bash
source scripts/env.sh
python -m pytest -q paper/scripts experiments/mgpu/tests
```

## Running the experiments

Activate the environment with `source scripts/env.sh` and run from the repository root.
Every program starts from the first-frame model `experiments/g0/out/<video>/frame0.pt`. `g0.py` fits it on its first run for a video (10,000 steps).

**Quality, emulated on one GPU.** The schedules are emulated in order, so the multi-GPU quality can be studied on one device.

```bash
cd experiments/g0
python g0.py --seq basketball --frames 50 --tag _cc --sched seq seqn500 b8N62 wfcN500L62
python summarize.py
cd ../..
```

| Schedule name | Meaning |
|---|---|
| `seq`, `seqn<K>` | sequential, 2,000 or `K` steps per frame |
| `b<P>N<n>` | camera split: `n` steps with `P` cameras per step |
| `wfcN<N>L<L>` | frame split `N/L` with early handoff |
| `wfcN<N>L<L>b<B>` | mixed split with `B` cameras per group |

**Time, on several GPUs.** Each rank or worker uses one GPU. The output folder needs the first-frame model:

```bash
OUT=experiments/mgpu/out/run; mkdir -p $OUT/basketball
ln -sfn $PWD/experiments/g0/out/basketball/frame0.pt $OUT/basketball/frame0.pt

# camera split, 8 GPUs, 62 steps (8x62)
python experiments/mgpu/dp.py --seq basketball --ranks 8 --devices 0,1,2,3,4,5,6,7 --steps 62 --frames 20 \
  --reg shard --compile --eval skip --out $OUT
# frame split, 8 GPUs, 500/62, direct GPU handoff
python experiments/mgpu/bench/handoff_skip.py --seq basketball --workers 8 --devices 0,1,2,3,4,5,6,7 --N 500 --L 62 --frames 48 \
  --compile --transport d2d --eval skip --out $OUT
# mixed split, 2 groups of 4 GPUs
python experiments/mgpu/hybrid.py --seq basketball --groups 2 --ranks-per-group 4 --devices 0,1,2,3,4,5,6,7 --N 124 --L 62 --frames 20 \
  --reg shard --compile --eval skip --out $OUT
```

Each run writes a JSON file. `timing.frame_interval_s` is the time between completed frames in seconds.
The first compiled run on a machine is slower, so the paper discards a warm-up job.

**The paper's run lists**

- A100: `experiments/mgpu/bench/` ([README](experiments/mgpu/bench/README.md)), launched on Modal or locally.
- H100: `experiments/h100/` ([README](experiments/h100/README.md)), Slurm job scripts.
- Other methods, single-GPU emulation: `experiments/taogs/` ([README](experiments/taogs/README.md)) and `experiments/gstream/` ([README](experiments/gstream/README.md)).

## Hardware and software used in the paper

| Use | Hardware | Software |
|---|---|---|
| Main timings, hardware quality | 1–8 NVIDIA A100 on one host (Modal): SXM4-80GB for the fixed-target runs, 40 GB and 80 GB for the first sweep; 4 vCPU and 24 GiB RAM per GPU | Python 3.12, PyTorch 2.7.1 (CUDA 12.8), NCCL 2.26.2, Ubuntu 22.04 image |
| Repeated timings | 1–8 NVIDIA H100 80GB HBM3 on one host, driver 550.127.08, Slurm | Python 3.11, PyTorch 2.7.1 (CUDA 12.8), gcc 13 |
| Quality emulation, step profiles | one NVIDIA RTX 5070 Ti 16 GB, Linux | Python 3.11, PyTorch 2.7.1 (CUDA 12.8), gcc 13 |

The fixed-target juggle baseline for target A ran on one A100 80GB PCIe.
The H100 runs measure time only. Quality scores come from the A100 runs and from the emulation.

## Saved measurements

| Folder | Content |
|---|---|
| `experiments/g0/results/` | per-frame PSNR and SSIM of the emulated schedules |
| `experiments/mgpu/results/` | A100 timings (`modal_*`), hardware quality scores (`*/eval/`) |
| `experiments/h100/results/` | H100 timings |
| `experiments/taogs/results*/`, `experiments/gstream/results/` | the two other methods |
| `paper/figures/`, `paper/tables/` | output of `reproduce_figures.sh` |

`reproduce_figures.sh` rebuilds the generated plots and the A100 tables, and prints the H100 medians.
The camera-ready paper restyles some of them. The rendered views of the last appendix need saved models, which are too large to include.

Account names, host paths and raw job logs were removed from the saved files. The measurements were not changed.

## License

Our code is under the [MIT License](LICENSE). `scripts/setup.sh` downloads third-party code, which keeps its own terms.
The Gaussian rasterizer and TaoGS use the Gaussian-Splatting License, which allows research and evaluation but not commercial use.
See [THIRD_PARTY.md](THIRD_PARTY.md).
