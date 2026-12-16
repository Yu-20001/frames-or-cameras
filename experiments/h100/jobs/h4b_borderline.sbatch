#!/bin/bash
# Four H100, the two borderline target-B settings near the quality threshold:
# juggle camera 4x31 (missed target B by 0.0006 dB in one hardware run) and basketball frame 248/62 with GPU-to-GPU handoff.
# Same helpers and frame counts as h4_*.sbatch; run after h0 succeeded once.
#SBATCH -J ppf-h4b_border
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH -o h4b_borderline_%j.log
G=4
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h4b_borderline 4
d3_dir juggle basketball
hnode start
hdp W-TB-p4-n31 juggle 4 1 31 4
rep 3 hdp TB-p4-n31 juggle 4 1 31 20
hho W-D-w4 basketball 4 248 62 4
rep 3 hho D-w4-N248-L62 basketball 4 248 62 28
hnode end
job_finish
