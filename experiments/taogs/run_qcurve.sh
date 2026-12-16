#!/bin/bash
# TaoGS appearance "steps per frame -> quality" curve on the public data.
#   base:     TaoGS defaults (motion 6000, appearance 10000 per later frame), all stages
#   app<L>:   appearance only, reusing base's motion and base's frame-0 appearance, L steps per later frame
#             (app10000 = same path as the others at the default budget: noise floor + path check)
# Each run is skipped if its last checkpoint exists, so the script can be killed and restarted.
# usage: [TAG=_160] ./run_qcurve.sh K "10000 5000 2500 1250 625"   (TAG selects data/prepared<TAG> and runs<TAG>)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
K=$1; LS=${2:-"10000 5000 2500 1250 625"}
TAOGS=${TAOGS_ROOT:-$HERE/third_party/TaoGS}
PY="$TAOGS/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
TAG=${TAG:-}; PREP="$HERE/data/prepared$TAG"
SRC="$PREP/train_src"; ALL="$PREP/image_white"; VIS="$PREP/visibility.npz"
CAMS=$(cat "$PREP/heldout.txt")
R="$HERE/runs$TAG"; mkdir -p "$R"
cd "$TAOGS"

done_run() { [[ -f "$1/appearance/ckt/point_cloud_$((K - 1)).ply" ]]; }
evaluate() {
  [[ -f "$R/$1/eval/metrics.json" ]] && return 0
  mkdir -p "$R/$1/eval"
  "$PY" "$HERE/eval_taogs.py" --run "$R/$1" --source "$ALL" --frames 0 "$K" --cams $CAMS --out "$R/$1/eval" \
    > "$R/$1/eval/eval.log" 2>&1 || echo "FAILED eval $1"
}

if ! done_run "$R/base"; then
  rm -rf "$R/base"; mkdir -p "$R/base"
  echo "== base start $(date +%T)"
  "$PY" -u train.py -s "$SRC" -m "$R/base" --flow_path "$VIS" --frame_st 0 --frame_ed "$K" --parallel_load \
    2>&1 | while IFS= read -r l; do printf '%s %s\n' "$(date +%T.%N | cut -c1-12)" "$l"; done > "$R/base.log"
  done_run "$R/base" || { echo "FAILED base"; exit 1; }
fi
evaluate base

for L in $LS; do
  run="$R/app$L"
  if ! done_run "$run"; then
    rm -rf "$run"; mkdir -p "$run/appearance/ckt"
    cp "$R/base/appearance/ckt/point_cloud_0.ply" "$run/appearance/ckt/"
    echo "== app$L start $(date +%T)"
    "$PY" -u train.py -s "$SRC" -m "$run" --flow_path "$VIS" --stage appearance \
      --motion_folder "$R/base/motion/track" --skip_frame 0 --frame_st 0 --frame_ed "$K" \
      --appearance_rest_iters "$L" --parallel_load \
      2>&1 | while IFS= read -r l; do printf '%s %s\n' "$(date +%T.%N | cut -c1-12)" "$l"; done > "$R/app$L.log"
    done_run "$run" || { echo "FAILED app$L"; continue; }
  fi
  evaluate "app$L"
done
echo "QCURVE_DONE $(date +%T)"
