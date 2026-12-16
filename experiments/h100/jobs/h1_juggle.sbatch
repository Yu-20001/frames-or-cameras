#!/bin/bash
# One H100, juggle: every single-GPU candidate of both targets, the original schedule, and the equal-work partners of the camera rows.
#SBATCH -J ppf-h1_juggle
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH -o h1_juggle_%j.log
G=1
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h1_juggle 1
d3_dir juggle
hnode start
hdp W-E-p1 juggle 1 4 31 4
hseq W-S-seq juggle 62 4
rep 3 hdp E-p1-v8-n141 juggle 1 8 141 5
rep 3 hdp E-p1-v4-n325 juggle 1 4 325 5
rep 3 hdp E-p1-v4-n31 juggle 1 4 31 20
rep 3 hdp E-p1-v2-n62 juggle 1 2 62 20
rep 3 hseq S-seq-n62 juggle 62 20
rep 3 hseq S-seq-n125 juggle 125 20
rep 3 hdp E-p1-v8-n31 juggle 1 8 31 20
rep 2 hseq S-seq-n2000 juggle 2000 6
rep 2 hseq S-seq-n1000 juggle 1000 8
rep 1 hdp E-p1-v4-n62 juggle 1 4 62 20
rep 1 hdp E-p1-v4-n500 juggle 1 4 500 5
rep 1 hdp E-p1-v8-n250 juggle 1 8 250 5
hnode end
job_finish
