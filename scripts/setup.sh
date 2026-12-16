#!/usr/bin/env bash
# Build the environment for Dynamic 3D Gaussians: conda env (Python, CUDA 12.8 compiler, gcc 13), PyTorch,
# third-party code at fixed commits, the CUDA rasterizer, and the dataset.
# Usage: bash scripts/setup.sh            (needs conda or mamba, git, curl, unzip; about 15 GB of disk)
#   SKIP_DATA=1   do not download the dataset (about 540 MB)
#   TORCH_CUDA_ARCH_LIST=8.0   GPU architecture: 8.0 A100, 9.0 H100, 12.0 RTX 50 series (default: detected)
# Finished steps are skipped, so the script can be run again.
set -Eeuo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); E=$ROOT/experiments/env; G0=$ROOT/experiments/g0
C=${CONDA_EXE:-$(command -v mamba || command -v conda)} || { echo "conda or mamba is required" >&2; exit 2; }
say() { echo "[setup $(date +%T)] $*"; }

if [[ ! -x $E/bin/nvcc ]]; then
  say "conda environment -> $E"
  "$C" create -y -p "$E" --override-channels -c conda-forge -c nvidia \
    python=3.11 pip cuda-version=12.8 cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 \
    gxx_linux-64=13 gcc_linux-64=13 libgl libegl libglx libglib libgomp libudev libxcb xorg-libx11 libusb libidn2
fi
say "Python packages"
"$E/bin/python" -m pip install -q "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
"$E/bin/python" -m pip install -q -r "$ROOT/requirements.txt"

fetch() {  # fetch <url> <commit> <folder>
  [[ -d $3/.git ]] || git clone -q "$1" "$3"
  git -C "$3" checkout -q "$2"
}
mkdir -p "$G0/third_party" "$G0/data"
say "third-party code"
fetch https://github.com/JonathonLuiten/Dynamic3DGaussians.git 7dbbd4dec404308524ff402756bdb8143a2589b0 "$G0/third_party/Dynamic3DGaussians"
W=$G0/third_party/diff-gaussian-rasterization-w-depth
fetch https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110 "$W"

if ! compgen -G "$W/diff_gaussian_rasterization/_C*.so" > /dev/null; then
  ARCH=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u | paste -sd';')}
  say "CUDA rasterizer for architecture $ARCH"
  # gcc 13 needs this include
  grep -q '<cstdint>' "$W/cuda_rasterizer/rasterizer_impl.h" ||
    sed -i 's/#include <iostream>/#include <cstdint>\n#include <iostream>/' "$W/cuda_rasterizer/rasterizer_impl.h"
  source "$ROOT/scripts/env.sh"
  (cd "$W" && CUDA_HOME=$E TORCH_CUDA_ARCH_LIST=$ARCH CPATH=$E/targets/x86_64-linux/include \
     LIBRARY_PATH=$E/targets/x86_64-linux/lib python setup.py build_ext --inplace)
fi

if [[ -z ${SKIP_DATA:-} && ! -d $G0/data/data/basketball ]]; then
  say "dataset (about 540 MB)"
  curl -fL --retry 3 -o "$G0/data/data.zip" https://omnomnom.vision.rwth-aachen.de/data/Dynamic3DGaussians/data.zip
  unzip -q "$G0/data/data.zip" -d "$G0/data"
fi
say "done. Next: bash scripts/smoke_test.sh"
