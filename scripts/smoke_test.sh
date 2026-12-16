#!/usr/bin/env bash
# Short end-to-end check of the three splits on one GPU (two processes share the device over Gloo).
# It checks that the programs run; the times that it prints are not measurements.
# Usage: bash scripts/smoke_test.sh      needs about 6 GB of GPU memory.
# The first run also fits frame 0 (10,000 steps), which every schedule shares.
set -Eeuo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
SEQ=${SEQ:-basketball}; OUT=${OUT:-experiments/mgpu/out/smoke}; COMMON="--seq $SEQ --eval inline --out $OUT"
run() { echo "== $1"; shift; "$@"; }
[[ -f experiments/g0/out/$SEQ/frame0.pt ]] || run "frame 0 and a short sequential run" \
  python experiments/g0/g0.py --seq "$SEQ" --frames 2 --sched seqn62
mkdir -p "$OUT/$SEQ"; ln -sfn "$PWD/experiments/g0/out/$SEQ/frame0.pt" "$OUT/$SEQ/frame0.pt"
run "camera split, 2 ranks" python experiments/mgpu/dp.py $COMMON --frames 3 --ranks 2 --steps 20 --reg shard --backend gloo --devices 0,0
run "frame split, 2 workers" python experiments/mgpu/handoff.py $COMMON --frames 4 --workers 2 --N 40 --L 20 --devices 0,0
run "mixed split, 2 groups of 1" python experiments/mgpu/hybrid.py $COMMON --frames 4 --groups 2 --ranks-per-group 1 --N 40 --L 20 --reg shard --backend gloo --devices 0,0
echo "SMOKE_OK  results in $OUT/$SEQ"
