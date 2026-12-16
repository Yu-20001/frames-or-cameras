#!/bin/bash
# Eight H100, basketball: camera 8x250 (A), 8x62 and 8x45 (B); frame 500/62 d2d; mixed f2b4 and f4b2; last 8x164.
#SBATCH -J ppf-h8_basketball
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH -o h8_basketball_%j.log
G=8
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h8_basketball 8
d3_dir basketball
hnode start
hdp W-TA-p8-n250 basketball 8 1 250 4
rep 3 hdp TA-p8-n250 basketball 8 1 250 16
rep 3 hdp TB-p8-n62 basketball 8 1 62 20
rep 3 hdp TB-p8-n45 basketball 8 1 45 20
hho W-D-w8 basketball 8 500 62 4
rep 3 hho D-w8-L62-long basketball 8 500 62 48
hhy W-HT-f2b4 basketball 2 4 4
rep 3 hhy HT-f2b4 basketball 2 4 20
rep 3 hhy HT-f4b2 basketball 4 2 20
rep 3 hdp TA-p8-n164 basketball 8 1 164 16
hnode end
job_finish
