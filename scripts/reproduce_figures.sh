#!/usr/bin/env bash
# Rebuild the paper's generated figures and tables from the saved measurements (CPU only, about a minute).
# Output: paper/figures/*.pdf, paper/figures/*.json, paper/tables/*.tex. Also prints the H100 table.
# Usage: bash scripts/reproduce_figures.sh      PY=<python with matplotlib> to use another interpreter
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-experiments/env/bin/python}
[[ -x $(command -v "$PY") ]] || PY=python3
"$PY" paper/scripts/make_all.py
"$PY" paper/scripts/perframe_fig.py
"$PY" experiments/h100/h100tab.py experiments/h100/results
