#!/bin/bash
# LOCAL machine (not the H100 cluster): build the same env then conda-pack it, so the H100 cluster's login
# node only receives files and runs sbatch; h0_smoke unpacks it inside the job:
# the login node only submits jobs.
# usage: bash experiments/h100/build_env.sh   -> experiments/h100/out/h100_env.tar.gz
set -Eeuo pipefail
# setuptools, wheel and packaging are installed by conda at the versions requirements.txt pins, so pip
# leaves them alone and conda-pack sees one consistent copy (a pip-replaced setuptools packs as a broken mix).
# the H100 cluster has glibc 2.28. The compiler sysroot is pinned to 2.28 so what h0 compiles
# (rasterizer, Triton's launcher; CC is the env's gcc) links only 2.28 symbols, and open3d is 0.18.0
# (manylinux_2_27) instead of 0.19.0 (manylinux_2_31). The packed copy is scanned for GLIBC_2.29+.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$ROOT/experiments/h100/out; E=$OUT/h100env; mkdir -p "$OUT"
C=${CONDA_EXE:-$(command -v mamba || command -v conda)}
log() { echo "[build $(date +%T)] $*"; }
if [[ ! -x $E/bin/python ]]; then
  log "conda env"
  "$C" create -y -p "$E" --override-channels -c conda-forge -c nvidia \
    python=3.11 setuptools=78.1.1 wheel=0.45.1 packaging=25.0 cuda-version=12.8 cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 \
    gxx_linux-64=13 gcc_linux-64=13 sysroot_linux-64=2.28 \
    libgl libegl libglx libglib libgomp libudev libxcb xorg-libx11 libusb libidn2
fi
log "sysroot 2.28 (no-op when already pinned)"
"$C" install -y -p "$E" --override-channels -c conda-forge sysroot_linux-64=2.28
log "pip torch"
"$E/bin/python" -m pip install --no-cache-dir "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128
log "pip requirements (open3d 0.18.0 for glibc 2.28)"
grep -v '^open3d==' "$ROOT/experiments/h100/requirements.txt" > "$OUT/requirements_h100.txt"
echo 'open3d==0.18.0' >> "$OUT/requirements_h100.txt"
"$E/bin/python" -m pip install --no-cache-dir -r "$OUT/requirements_h100.txt"
"$E/bin/python" -c "import torch, torchvision, open3d, cv2; print('IMPORT_OK', torch.__version__, torch.version.cuda)"
log "conda-pack"
"$C" run -p "$E" true 2>/dev/null || true
command -v conda-pack >/dev/null || "$C" install -y -n base -c conda-forge conda-pack
PACK=$(dirname "$C")/conda-pack
rm -f "$OUT/h100_env.tar.gz"
"$PACK" -p "$E" -o "$OUT/h100_env.tar.gz" --ignore-editable-packages --n-threads 8
# check the packed copy, not the source env: unpack elsewhere, fix prefixes, import and build-tool check
T=$OUT/h100env_check; rm -rf "$T"; mkdir -p "$T"; tar -xzf "$OUT/h100_env.tar.gz" -C "$T"
"$T/bin/python" "$T/bin/conda-unpack"
"$T/bin/python" -c "import setuptools, torch, torchvision, open3d, cv2, torch.utils.cpp_extension; print('PACKED_IMPORT_OK', setuptools.__version__, torch.__version__)"
"$T/bin/nvcc" --version | tail -1
log "glibc scan (the H100 cluster has 2.28)"
BAD=$(find "$T" -type f \( -name '*.so*' -o -perm -u+x \) -print0 | xargs -0 -P8 -n100 sh -c '
  for f; do v=$(objdump -T "$f" 2>/dev/null | grep -o "GLIBC_2\.[0-9]*" | sort -uV | tail -1)
    [ -n "$v" ] && [ "${v#GLIBC_2.}" -gt 28 ] && echo "$v ${f#$0/}"; done; true' "$T" | sort)
# tensorboard's data server binary is never run (nothing imports tensorboard)
BAD=$(grep -v ' lib/python3.11/site-packages/tensorboard_data_server/' <<<"$BAD" || true)
[[ -z $BAD ]] || { echo "ABORT: needs glibc > 2.28:"; echo "$BAD"; exit 3; }
echo "GLIBC_OK (max 2.28)"; rm -rf "$T"
sha256sum "$OUT/h100_env.tar.gz"; ls -la "$OUT/h100_env.tar.gz"
log "BUILD_ENV_OK"
