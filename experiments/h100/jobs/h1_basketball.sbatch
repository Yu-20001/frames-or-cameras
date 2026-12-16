#!/bin/bash
# One H100, basketball: every single-GPU candidate of both targets, the original schedule, and the equal-work partners of the camera rows.
#SBATCH -J ppf-h1_basketball
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH -o h1_basketball_%j.log
G=1
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h1_basketball 1
d3_dir basketball
hnode start
hdp W-E-p1 basketball 1 4 62 4
hseq W-S-seq basketball 62 4
rep 3 hdp E-p1-v4-n295 basketball 1 4 295 5
rep 3 hdp E-p1-v8-n164 basketball 1 8 164 5
rep 3 hseq S-seq-n151 basketball 151 20
rep 3 hseq S-seq-n163 basketball 163 20
rep 2 hdp E-p1-v4-n62 basketball 1 4 62 20
rep 2 hseq S-seq-n2000 basketball 2000 6
rep 2 hseq S-seq-n1000 basketball 1000 8
rep 1 hdp E-p1-v8-n45 basketball 1 8 45 20
rep 1 hdp E-p1-v8-n62 basketball 1 8 62 20
rep 1 hdp E-p1-v4-n500 basketball 1 4 500 5
rep 1 hdp E-p1-v8-n250 basketball 1 8 250 5
hnode end
job_finish
