# TaoGS appearance stage, single-GPU emulation

These scripts emulate the two splits for the appearance stage of [TaoGS](https://github.com/HiFi-Human/TaoGS) without modifying its files.

| File | Purpose |
|---|---|
| `wf_appearance.py` | frame split with early handoff |
| `cam_appearance.py` | camera split |
| `run_qcurve.sh` | the sequential run, and shorter sequential budgets |
| `eval_taogs.py` | PSNR and SSIM on held-out cameras |
| `profile_step.py` | time breakdown of one step |
| `mgpu_appearance.py`, `bench/` | multi-GPU camera split; used in the paper only for a two-GPU profile |

## Setup

1. Clone TaoGS into `third_party/TaoGS`, check out `4f7bb76`, and install it as its README says, with its environment in `third_party/TaoGS/.venv`. Set `TAOGS_ROOT` if it is somewhere else. With gcc 13 we also added
   - `#include <cstdint>` in `third_party/diff-gaussian-rasterization-taming/cuda_rasterizer/rasterizer_impl.h`,
   - `#include <cfloat>` in `third_party/simple-knn/simple_knn.cu`,
   - `@torch.no_grad()` on `get_photometric_mask` in `utils/graph_utils.py`.
2. Clone [TaoGS_Dataset](https://github.com/HiFi-Human/TaoGS_Dataset) (commit `751d1ed`) into `third_party/TaoGS_Dataset`. Download the sequence `4K_Actor3_Draw_Sword_1` as it describes, and unzip it into `data/seq`.

## Runs

The high-motion segment is frames 160–189 and the low-motion segment is frames 220–249.

```bash
cd experiments/taogs
./prep.sh data/seq 160 190                     # extract, matte, undistort
./prep2.sh 160 30 _160                         # renumber, visibility, held-out cameras
TAG=_160 ./run_qcurve.sh 30 "2500 1250 625"    # sequential base and shorter budgets
PY=third_party/TaoGS/.venv/bin/python
$PY cam_appearance.py --base runs_160/base --prepared data/prepared_160 --out runs_160/camB8N1250 --frames 30 --n 1250 --b 8
$PY wf_appearance.py --help
```

`prep2.sh` needs a point cloud at `data/src/points3d.ply`, converted from the sequence's `sparse/0/points3D.bin`. The TaoGS preprocessing checks that it exists; training does not read it.
