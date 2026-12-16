# Compiler environment for the 3DGStream CUDA extensions (CUDA 12.8 toolkit, gcc 13).
# Usage: CUDA_TOOLKIT=<conda prefix> source experiments/gstream/env.sh   (see experiments/gstream/README.md)
T=${CUDA_TOOLKIT:-$(pwd)/cuda_env}
export CUDA_HOME=$T PATH=$T/bin:$PATH CC=$T/bin/x86_64-conda-linux-gnu-gcc CXX=$T/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0} TCNN_CUDA_ARCHITECTURES=${TCNN_CUDA_ARCHITECTURES:-120}
export CPATH=$T/targets/x86_64-linux/include LIBRARY_PATH=$T/targets/x86_64-linux/lib:$T/lib:$T/lib/stubs
