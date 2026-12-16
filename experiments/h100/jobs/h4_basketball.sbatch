#!/bin/bash
# Four H100, basketball: camera 4x500 (A) and 4x62 (B); frame 372/93 (B) and 500/125 d2d; mixed f2b2.
#SBATCH -J ppf-h4_basketball
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:32:00
#SBATCH --no-requeue
#SBATCH -o h4_basketball_%j.log
G=4
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h4_basketball 4
d3_dir basketball
hnode start
hdp W-TA-p4-n500 basketball 4 1 500 4
rep 3 hdp TA-p4-n500 basketball 4 1 500 12
rep 3 hdp TB-p4-n62 basketball 4 1 62 20
hho W-D-w4 basketball 4 372 93 4
rep 3 hho D-w4-N372-L93 basketball 4 372 93 28
rep 2 hho D-w4-N500-L125 basketball 4 500 125 16
hhy W-HT-f2b2 basketball 2 2 4
rep 3 hhy HT-f2b2 basketball 2 2 20
hnode end
job_finish
