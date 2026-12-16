#!/bin/bash
# Four H100, juggle: camera 4x500 (A) and 4x62 (B); frame 248/62 (B) and 500/125 d2d; mixed f2b2.
#SBATCH -J ppf-h4_juggle
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:32:00
#SBATCH --no-requeue
#SBATCH -o h4_juggle_%j.log
G=4
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h4_juggle 4
d3_dir juggle
hnode start
hdp W-TA-p4-n500 juggle 4 1 500 4
rep 3 hdp TA-p4-n500 juggle 4 1 500 12
rep 3 hdp TB-p4-n62 juggle 4 1 62 20
hho W-D-w4 juggle 4 248 62 4
rep 3 hho D-w4-N248-L62 juggle 4 248 62 28
rep 2 hho D-w4-N500-L125 juggle 4 500 125 16
hhy W-HT-f2b2 juggle 2 2 4
rep 3 hhy HT-f2b2 juggle 2 2 20
hnode end
job_finish
