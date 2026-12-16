#!/bin/bash
# After prep.sh: renumber frames [S, S+K) to 0..K-1, run TaoGS's prepare_processed_sequence.py
# (CoTracker visibility, resize to 1920x1080) for ALL cameras, then pick held-out cameras (split.py).
# usage: ./prep2.sh S K [TAG]   (TAG: suffix for data/src<TAG> and data/prepared<TAG>, so windows do not overwrite each other)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
S=$1; K=$2; TAG=${3:-}
TAOGS=${TAOGS_ROOT:-$HERE/third_party/TaoGS}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
SRC="$HERE/data/src$TAG"; OUT="$HERE/data/prepared$TAG"
[[ -e "$OUT" ]] && { echo "FAILED $OUT exists, refusing to overwrite"; exit 1; }
mkdir -p "$SRC"
# prepare_processed_sequence.py checks for a point cloud; EDGS initialisation does not read it
[[ -f "$SRC/points3d.ply" ]] || cp "$HERE/data/src/points3d.ply" "$SRC/points3d.ply"
ln -sfn ../seq/image_undistortion_white/colmap "$SRC/colmap"
for ((k = 0; k < K; k++)); do ln -sfn "../seq/image_undistortion_white/$((S + k))" "$SRC/$k"; done
cd "$TAOGS"
"$TAOGS/.venv/bin/python" scripts/prepare_processed_sequence.py --source "$SRC" --output "$OUT" --frame-ed "$K" \
  --cotracker-root third_party/co-tracker --checkpoint third_party/co-tracker/checkpoints/scaled_offline.pth
"$TAOGS/.venv/bin/python" "$HERE/split.py" "$OUT" 4
echo "PREP2_DONE $(date +%T)"
