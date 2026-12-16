# H100 (the H100 cluster) target-table jobs. Sourced by every h*.sbatch AFTER setting G (GPUs of the job).
# Reuses h100/lib.sh (job_init, run_step, job_finish). Commands are the same as the Modal `tgt`
# plan of mgpu/bench/matrix.py (dp.py / handoff_skip.py, compiled, sharded regulariser, no eval),
# so the result files have the same names and meaning; only the hardware differs.
# Local rehearsal: BACKEND=gloo LOCAL_ONE_GPU=1 PY=<venv python> BUDGET_S=<s> sbatch-less bash <job>.sbatch
# Full rehearsal of the the H100 cluster flow (unpack + compile): LOCAL_REHEARSAL=1 HBUILD_ARCH=12.0 BACKEND=gloo LOCAL_ONE_GPU=1
: "${G:?set G before sourcing}"
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
[[ -f $ROOT/h100/lib.sh ]] || { echo "Submit from the experiments directory." >&2; exit 2; }
# leave 150 s of the Slurm limit for packing (the tar of json and logs takes seconds)
if [[ -n ${SLURM_JOB_ID:-} && -z ${BUDGET_S:-} ]]; then
  limit_min=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F: '{ if (NF==3) print $1*60+$2; else print $1 }')
  [[ $limit_min =~ ^[0-9]+$ ]] && BUDGET_S=$(( limit_min * 60 - 150 ))
  BUDGET_S=${BUDGET_S:-1500}
fi
devs() {  # devs <n>: device list for n ranks
  if [[ -n ${LOCAL_ONE_GPU:-} ]]; then yes 0 | head -n "$1" | paste -sd,; else seq -s, 0 $(( $1 - 1 )); fi
}
DEVICES=$(devs "$G")
# The env is not installed on the login node (login node only submits and compiles). It
# arrives packed by conda-pack (experiments/h100/build_env.sh) next to the experiments directory,
# and the first job (h0) unpacks it here, inside Slurm. ENV_TGZ overrides where the archive is.
ENV_TGZ=${ENV_TGZ:-$ROOT/../../h100_env.tar.gz}
if [[ ! -x $ROOT/env/bin/python && ( -n ${SLURM_JOB_ID:-} || -n ${LOCAL_REHEARSAL:-} ) ]]; then
  [[ -f $ENV_TGZ ]] || { echo "ABORT: no env: put h100_env.tar.gz at $ENV_TGZ" >&2; exit 2; }
  mkdir -p "$ROOT/setup_logs/done"
  (
    flock 9
    if [[ ! -x $ROOT/env/bin/python ]]; then
      echo "=== unpack env from $ENV_TGZ $(date +%T)"
      rm -rf "$ROOT/env.tmp" && mkdir -p "$ROOT/env.tmp" &&
      tar -xzf "$ENV_TGZ" -C "$ROOT/env.tmp" && mv "$ROOT/env.tmp" "$ROOT/env" &&
      "$ROOT/env/bin/python" "$ROOT/env/bin/conda-unpack" &&
      touch "$ROOT/setup_logs/done/env_unpacked" && echo "=== env ready $(date +%T)"
    fi
  ) 9> "$ROOT/setup_logs/env.lock"
  [[ -x $ROOT/env/bin/python ]] || { echo "ABORT: env unpack failed" >&2; exit 2; }
fi
# the H100 cluster ran NVIDIA driver 550 (CUDA 12.4). torch's cu128 libraries run on it by CUDA minor-version
# compatibility, but Triton (torch.compile) assembles with its own CUDA 12.8 ptxas; if h0 finds that this
# fails, it records the cluster's CUDA 12.4 ptxas here and every later job uses it.
[[ -s $ROOT/setup_logs/done/triton_ptxas ]] && export TRITON_PTXAS_PATH=$(cat "$ROOT/setup_logs/done/triton_ptxas")
# Jobs need no module: torch's wheels bring their CUDA libraries and NCCL, and the env has its own nvcc 12.8
# and gcc 13. Drop any CUDA module the login shell had loaded (sbatch copies the environment), so its
# libraries cannot shadow torch's; the driver (libcuda) comes from the node's system path.
strip_cuda() { local IFS=: p out=(); for p in $1; do [[ -z $p || $p == */cuda* ]] || out+=("$p"); done; echo "${out[*]}"; }
PATH=$(strip_cuda "$PATH"); LD_LIBRARY_PATH=$(strip_cuda "${LD_LIBRARY_PATH:-}")
unset CUDA_HOME CUDA_PATH CUDA_ROOT
source "$ROOT/h100/lib.sh"
echo "=== env: PY=$PY nvcc=$(command -v nvcc || echo none) LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
cd "$ROOT"

# hbuild: compile the Dynamic3DGS rasterizer for H100 (sm_90) inside a job (not on the login node).
hbuild() {
  local W=$ROOT/g0/third_party/diff-gaussian-rasterization-w-depth
  if compgen -G "$W/diff_gaussian_rasterization/_C*.so" > /dev/null; then echo "=== rasterizer already built"; return 0; fi
  grep -q '<cstdint>' "$W/cuda_rasterizer/rasterizer_impl.h" ||
    sed -i 's/#include <iostream>/#include <cstdint>\n#include <iostream>/' "$W/cuda_rasterizer/rasterizer_impl.h"
  CUDA_HOME=$ROOT/env TORCH_CUDA_ARCH_LIST=${HBUILD_ARCH:-9.0} MAX_JOBS=${SLURM_CPUS_PER_TASK:-8} \
  CPATH=$ROOT/env/targets/x86_64-linux/include LIBRARY_PATH=$ROOT/env/targets/x86_64-linux/lib \
    run_step build_rasterizer 60 bash -c "cd '$W' && '$PY' setup.py build_ext --inplace" &&
  compgen -G "$W/diff_gaussian_rasterization/_C*.so" > /dev/null &&
  mkdir -p "$ROOT/setup_logs/done" && touch "$ROOT/setup_logs/done/build_rasterizer_d3dgs"
}

# hdp <tag> <seq> <ranks> <views per rank> <steps> <frames>: camera split (ranks=1: one-GPU multi-view baseline)
hdp() {
  run_step "$1" 60 "$PY" mgpu/dp.py --seq "$2" --frames "$6" --ranks "$3" --steps "$5" --reg shard \
    --backend "$BACKEND" --views-per-rank "$4" --compile --eval skip --devices "$(devs "$3")" \
    --tag "_$1" --out "$OUT/d3"
}
# hseq <tag> <seq> <steps> <frames>: one-GPU sequential baseline
hseq() {
  run_step "$1" 60 "$PY" h100/handoff_run.py --seq "$2" --frames "$4" --workers 1 --N "$3" --L "$3" \
    --eval skip --sequential --compile --devices 0 --tag "_$1" --out "$OUT/d3"
}
# hho <tag> <seq> <workers> <N> <L> <frames>: frame split, GPU-to-GPU hand-off (d2d)
hho() {
  run_step "$1" 90 "$PY" h100/handoff_run.py --seq "$2" --frames "$6" --workers "$3" --N "$4" --L "$5" \
    --eval skip --compile --transport d2d --devices "$(devs "$3")" --tag "_$1" --out "$OUT/d3"
}
# rep <n> <function> <tag> <args...>: n repeats, tags <tag>-r1..rn
rep() {
  local n=$1 fn=$2 tag=$3 i; shift 3
  for (( i = 1; i <= n; i++ )); do "$fn" "$tag-r$i" "$@"; done
}
# hhy <tag> <seq> <groups> <cameras per group> <frames>: mixed split (hybrid.py), N = 62 x groups, L = 62
# (the repeated-run settings on the A100s; hybrid.py has no d2d transport, as on Modal).
hhy() {
  local n=$(( $3 * $4 ))
  run_step "$1" 90 "$PY" mgpu/hybrid.py --seq "$2" --frames "$5" --groups "$3" --ranks-per-group "$4" \
    --N $(( 62 * $3 )) --L 62 --reg shard --compile --backend "$BACKEND" --eval skip \
    --devices "$(devs "$n")" --tag "_$1" --out "$OUT/d3"
}
# hnode <label>: who else is on the node (1- and 4-GPU jobs share nodes), so a slow repeat can be explained.
hnode() {
  { echo "== $1 $(date '+%F %T') $(uname -n)"; cat /proc/loadavg
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,clocks.sm,temperature.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; } >> "$OUT/node.txt" 2>&1
}
