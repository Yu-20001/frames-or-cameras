# 3DGStream, single-GPU emulation

`emulate.py` runs the training loop of 3DGStream with a camera split (`--b`), fewer steps or an early handoff (`--handoff`). There is no multi-GPU timing for this method.

## Setup

Uses its own virtual environment. Needs [uv](https://docs.astral.sh/uv/), ImageMagick, ffmpeg and the compiler environment from `scripts/setup.sh`.
We built it on an RTX 5070 Ti; for another GPU set `TORCH_CUDA_ARCH_LIST` and `TCNN_CUDA_ARCHITECTURES`.

```bash
cd experiments/gstream
git clone https://github.com/SJoJoK/3DGStream.git third_party/3DGStream
git -C third_party/3DGStream checkout 747ddfef646edf3ea628f2bd13b7bedce7c5fe47
git -C third_party/3DGStream submodule update --init submodules/simple-knn submodules/diff-gaussian-rasterization
export CUDA_TOOLKIT=$PWD/../env; source ./env.sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python numpy pillow tqdm plyfile setuptools wheel ninja opencv-python-headless pycolmap commentjson torchviz kornia
mkdir -p build && cp -r third_party/3DGStream/submodules/{simple-knn,diff-gaussian-rasterization} build/
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git build/tiny-cuda-nn
git -C build/tiny-cuda-nn checkout 3daa6e5b8b8e && git -C build/tiny-cuda-nn submodule update --init --recursive
rm -rf build/diff-gaussian-rasterization/third_party/glm
git clone https://github.com/g-truc/glm.git build/diff-gaussian-rasterization/third_party/glm
git -C build/diff-gaussian-rasterization/third_party/glm checkout 5c46b9c07008
# gcc 13 needs these includes
sed -i 's/#include <iostream>/#include <cstdint>\n#include <iostream>/' build/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
sed -i 's/#include "cuda_runtime.h"/#include <cfloat>\n#include "cuda_runtime.h"/' build/simple-knn/simple_knn.cu
uv pip install --python .venv/bin/python --no-build-isolation ./build/diff-gaussian-rasterization ./build/simple-knn ./build/tiny-cuda-nn/bindings/torch
```

## Data and runs

Download `flame_steak.zip` (1.2 GB) from the [Neural 3D Video release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) and unzip it into `data/raw/`.

```bash
.venv/bin/python prepare_data.py --frames 50
.venv/bin/python smoke.py                                # checks the CUDA extensions
.venv/bin/python baseline.py --help                      # the authors' unmodified training
.venv/bin/python emulate.py --help                       # camera split, fewer steps, early handoff
```

The initial 3D Gaussians and the warmed-up transformation cache are the ones supplied by the 3DGStream authors.
