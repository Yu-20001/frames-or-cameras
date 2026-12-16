#!/bin/bash
# Runs G0 for one sequence. Decisive schedules first. Resumable: finished schedules are skipped.
# Usage: ./run_g0.sh <seq>     (log: out/<seq>/run.log)
cd "$(dirname "$0")"; mkdir -p out/$1
exec .venv/bin/python g0.py --seq $1 --frames 50 \
  --sched seq wf8 group8 groupx8 wf16 group16 wf4 group4 wfr8 >> out/$1/run.log 2>&1
