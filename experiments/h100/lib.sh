# Shared by every job script: source it, then job_init, run_step ..., job_finish.
# The caller sets ROOT (the experiments/ directory) before sourcing.
#
# Switches for the local rehearsal (defaults are the the H100 cluster values):
#   PY / PY_TAOGS  interpreters for Dynamic3DGS / TaoGS      ($ROOT/env/bin/python)
#   DEVICES        CUDA indices of the two ranks             (0,1; locally 0,0)
#   BACKEND        torch.distributed backend                 (nccl; locally gloo)
#   BUDGET_S       seconds the steps of one job may use      (300, the job limit is 360)
#   OUT_BASE       where results go                          ($ROOT/h100/out)
set -uo pipefail

PY=${PY:-$ROOT/env/bin/python}
PY_TAOGS=${PY_TAOGS:-$PY}
DEVICES=${DEVICES:-0,1}
BACKEND=${BACKEND:-nccl}
BUDGET_S=${BUDGET_S:-300}
OUT_BASE=${OUT_BASE:-$ROOT/h100/out}
TAOGS_BASE=$ROOT/taogs/runs_160/base
TAOGS_PREPARED=$ROOT/taogs/data/prepared_160
export TAOGS_ROOT=${TAOGS_ROOT:-$ROOT/taogs/third_party/TaoGS}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$ROOT/inductor_cache}
if [[ -d $ROOT/env/bin ]]; then
  # torch.compile needs a C compiler and ptxas at run time; open3d and opencv need the env's libGL etc.
  export PATH="$ROOT/env/bin:$PATH"
  export CC="$ROOT/env/bin/x86_64-conda-linux-gnu-gcc" CXX="$ROOT/env/bin/x86_64-conda-linux-gnu-g++"
  export LD_LIBRARY_PATH="$ROOT/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

FAILED_STEPS=""
JOB_FINISHED=0
RUNNING_STEP=""
RUNNING_SINCE=0

# job_init <job name> <number of GPUs>
job_init() {
  JOB=$1
  JOBID=${SLURM_JOB_ID:-local}
  OUT=$OUT_BASE/${JOB}_$JOBID
  if [[ -e $OUT ]]; then
    # TaoGS resumes from finished checkpoints, so an old directory would silently skip work.
    echo "ABORT: $OUT already exists; move it away first" >&2
    exit 2
  fi
  mkdir -p "$OUT/logs"
  SECONDS=0
  printf '{"job": "%s", "jobid": "%s", "gpus": %s, "devices": "%s", "backend": "%s", "budget_s": %s}\n' \
    "$JOB" "$JOBID" "$2" "$DEVICES" "$BACKEND" "$BUDGET_S" > "$OUT/job.json"
  printf 'step\trc\tseconds\n' > "$OUT/status.tsv"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader > "$OUT/gpus.csv" 2>&1
  echo "=== $JOB (job $JOBID) $(date '+%F %T') out=$OUT"
  cat "$OUT/gpus.csv"
  trap 'job_interrupted' TERM INT
}

# A job that is stopped from outside is never "ok": record the step it was in and pack the rest.
job_interrupted() {
  echo "SIGNAL: stopped from outside; packing what is finished"
  if [[ -n $RUNNING_STEP ]]; then
    printf '%s\tkilled\t%s\n' "$RUNNING_STEP" $(( SECONDS - RUNNING_SINCE )) >> "$OUT/status.tsv"
  fi
  FAILED_STEPS+=" ${RUNNING_STEP:-job}(interrupted)"
  job_finish
  exit 143
}

# d3_dir: output root of the Dynamic3DGS programs, with the frame-0 checkpoints linked in
d3_dir() {
  local seq
  for seq in "$@"; do
    mkdir -p "$OUT/d3/$seq"
    ln -sfn "$ROOT/g0/out/$seq/frame0.pt" "$OUT/d3/$seq/frame0.pt"
  done
}

# run_step <name> <least seconds worth starting with> <command...>
# Runs inside what is left of BUDGET_S; its output goes to logs/<name>.log as it is produced.
run_step() {
  local name=$1 least=$2 left rc began
  shift 2
  left=$(( BUDGET_S - SECONDS ))
  if (( left < least )); then
    echo "=== SKIP $name: ${left}s left, needs ${least}s"
    printf '%s\tskip\t0\n' "$name" >> "$OUT/status.tsv"
    FAILED_STEPS+=" $name(skipped)"
    return 1
  fi
  echo "=== STEP $name (limit ${left}s) $(date +%T)"
  printf '%q ' "$@" > "$OUT/logs/$name.log"; echo >> "$OUT/logs/$name.log"
  began=$SECONDS
  RUNNING_STEP=$name RUNNING_SINCE=$began
  timeout --signal=TERM --kill-after=10 "$left" "$@" >> "$OUT/logs/$name.log" 2>&1
  rc=$?
  RUNNING_STEP=""
  printf '%s\t%s\t%s\n' "$name" "$rc" $(( SECONDS - began )) >> "$OUT/status.tsv"
  if (( rc != 0 )); then
    echo "STEP_FAILED $name rc=$rc after $(( SECONDS - began ))s (rc 124 or 137: out of time). Log tail:"
    tail -n 25 "$OUT/logs/$name.log"
    FAILED_STEPS+=" $name"
  else
    echo "STEP_OK $name $(( SECONDS - began ))s"
    grep -aE 'MGPU frame|CAM frame|frame [0-9]+: .* train|H100_|CHECK_|WARNING' "$OUT/logs/$name.log" | tail -n 12
  fi
  return "$rc"
}

# The three kinds of Dynamic3DGS timing run. All are timing only (no evaluation, nothing saved),
# compiled and with the sharded regulariser, as in the target plan of mgpu/bench/matrix.py. The step
# name is also the tag of the result file, which is how ingest.py finds it.
# d3_seq <step> <seq> <steps> <frames>: sequential baseline on 1 GPU
d3_seq() {
  run_step "$1" 45 "$PY" h100/handoff_run.py --seq "$2" --N "$3" --L "$3" --frames "$4" --workers 1 \
    --sequential --compile --devices "${DEVICES%%,*}" --out "$OUT/d3" --tag "_$1"
}
# d3_dp <step> <seq> <ranks> <cameras per rank> <steps> <frames>: camera split
d3_dp() {
  local devices=${DEVICES%%,*}
  (( $3 > 1 )) && devices=$DEVICES
  run_step "$1" 45 "$PY" mgpu/dp.py --seq "$2" --ranks "$3" --views-per-rank "$4" --steps "$5" --frames "$6" \
    --devices "$devices" --backend "$BACKEND" --reg shard --compile --eval skip --out "$OUT/d3" --tag "_$1"
}
# d3_handoff <step> <seq> <steps> <release step> <frames>: frame split on 2 GPUs
d3_handoff() {
  run_step "$1" 60 "$PY" h100/handoff_run.py --seq "$2" --N "$3" --L "$4" --frames "$5" --workers 2 \
    --compile --devices "$DEVICES" --out "$OUT/d3" --tag "_$1"
}

# Packs the small result files (no checkpoints) and prints the archive name.
job_finish() {
  (( JOB_FINISHED )) && return 0
  JOB_FINISHED=1
  if [[ -z $FAILED_STEPS ]]; then
    echo "JOB_STATUS ok (${SECONDS}s)"
  else
    echo "JOB_STATUS failed:$FAILED_STEPS (${SECONDS}s)"
  fi
  echo "${FAILED_STEPS:-ok}" > "$OUT/job_status.txt"
  # the Slurm log, as far as it has been written
  cp "${ROOT}/${JOB}_${JOBID}.log" "$OUT/slurm.log" 2>/dev/null
  if tar -czf "$OUT.tar.gz.tmp" -C "$OUT_BASE" --exclude='*.ply' --exclude='*.npz' --exclude='*.npy' \
       --exclude='*.pt' --exclude='cpc' "$(basename "$OUT")" && mv "$OUT.tar.gz.tmp" "$OUT.tar.gz"; then
    echo "JOB_DONE $OUT.tar.gz"
  else
    echo "PACK_FAILED: bring the directory $OUT back instead" >&2
    return 1
  fi
}
