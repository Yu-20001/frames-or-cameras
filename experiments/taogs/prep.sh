#!/bin/bash
# Prepare frames [S, E) of a TaoGS_Dataset sequence with the official scripts
# (TaoGS_Dataset: extract -> BMv2 matting -> pycolmap undistort; TaoGS: prepare_processed_sequence).
# Frames are processed in chunks and the 4K intermediates are deleted after each chunk.
# Uses the TaoGS checkout (its .venv and BackgroundMattingV2) with PYTHONDONTWRITEBYTECODE=1; outputs go here.
#
# usage: ./prep.sh SEQ_DIR S E [CHUNK]
#   SEQ_DIR: unzipped sequence (data1.mp4 ... data81.mp4, bg/, sparse/0, colmap/)
#   output:  SEQ_DIR/image_undistortion_white/<t>/  (absolute frame numbers, 4K, undistorted, white bg)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SEQ="$(cd "$1" && pwd)"; S=$2; E=$3; CHUNK=${4:-10}
TAOGS=${TAOGS_ROOT:-$HERE/third_party/TaoGS}
export PATH="$TAOGS/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORK="$HERE/work"                      # cwd for the official scripts (they use relative paths)
mkdir -p "$WORK"
ln -sfn "$HERE/third_party/TaoGS_Dataset/scripts" "$WORK/scripts"
ln -sfn "$TAOGS/third_party/BackgroundMattingV2" "$WORK/BackgroundMattingV2"
cd "$WORK"
N=$(ls "$SEQ"/data*.mp4 | wc -l)
for ((s = S; s < E; s += CHUNK)); do
  e=$(( s + CHUNK < E ? s + CHUNK : E ))
  if [[ -d "$SEQ/image_undistortion_white/$((e - 1))" ]] && \
     [[ $(ls "$SEQ/image_undistortion_white/$((e - 1))" | wc -l) -ge $N ]]; then
    echo "chunk [$s,$e) already done"; continue
  fi
  echo "== chunk [$s,$e) extract $(date +%T)"
  ls "$SEQ"/data*.mp4 | xargs -P 8 -I{} python scripts/extract_video.py {} --start $s --end $e > /dev/null 2>&1
  echo "== chunk [$s,$e) matting $(date +%T)"
  python scripts/matting.py --cam_num $N --start $s --end $e --data_path "$SEQ"
  echo "== chunk [$s,$e) undistort $(date +%T)"
  python scripts/undistort.py --start $s --end $e --data_path "$SEQ"
  for ((t = s; t < e; t++)); do
    n=$(ls "$SEQ/image_undistortion_white/$t" | wc -l)
    [[ $n -ge $N ]] || { echo "FAILED frame $t has $n images"; exit 1; }
    rm -rf "$SEQ/raw/$t" "$SEQ/images/$t" "$SEQ/image_white/$t"
  done
  df -h "$SEQ" | tail -1
done
mkdir -p "$SEQ/image_undistortion_white"
[[ -d "$SEQ/image_undistortion_white/colmap" ]] || cp -r "$SEQ/colmap" "$SEQ/image_undistortion_white/colmap"
echo "PREP_DONE $(date +%T)"
