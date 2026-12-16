#!/bin/bash
# Compile the rasterizer (in the job, not on the login node), then check on 2 H100: import, then a very short run of each program (NCCL, d2d hand-off).
#SBATCH -J ppf-h0_smoke
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH -o h0_smoke_%j.log
G=2
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h0_smoke 2
d3_dir basketball
run_step nvidia_smi 5 nvidia-smi
hbuild || { job_finish; exit 1; }
nvidia-smi topo -m > "$OUT/topology.txt" 2>&1
run_step import_d3dgs 20 "$PY" h100/check_imports.py d3dgs || { job_finish; exit 1; }
hseq smoke-seq basketball 20 3
if [[ $FAILED_STEPS == *smoke-seq* && -z ${TRITON_PTXAS_PATH:-} ]]; then
  # the first compiled run failed: retry with the cluster's CUDA 12.4 ptxas (driver 550); keep it if that works.
  P124=${P124:-/opt/cuda-12.4/bin/ptxas}
  if [[ -x $P124 ]]; then
    export TRITON_PTXAS_PATH=$P124
    FAILED_STEPS=${FAILED_STEPS/ smoke-seq/}; FAILED_STEPS=${FAILED_STEPS/smoke-seq/}
    hseq smoke-seq-ptxas124 basketball 20 3 &&
      echo "$P124" > "$ROOT/setup_logs/done/triton_ptxas" && echo "=== using $P124 for Triton from now on"
  fi
fi
hdp smoke-dp2 basketball 2 1 20 3
hho smoke-d2d2 basketball 2 40 20 4
hhy smoke-hy2 basketball 2 1 3
job_finish
[[ -z $FAILED_STEPS ]]
