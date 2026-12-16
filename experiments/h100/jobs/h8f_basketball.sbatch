#!/bin/bash
# Eight H100, basketball, the camera and mixed steps (the 500/62 frame split ran in h8_basketball).
#SBATCH -J ppf-h8f_basketball
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=00:24:00
#SBATCH --no-requeue
#SBATCH -o h8f_basketball_%j.log
G=8
# Thread limit: h8_basketball failed in every camera and mixed step with "can't start new
# thread": the job inherits a soft RLIMIT_NPROC of 2048 (threads per user, hard 8253439), and
# 8 compiled ranks need more. Raise the soft limit to 16384 (4x margin over what 4 GPUs needed); nothing else changes.
ulimit -Su 16384
echo "=== nproc soft $(ulimit -Su) hard $(ulimit -Hu)"
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h8f_basketball 8
d3_dir basketball
hnode start
hdp W-TA-p8-n250 basketball 8 1 250 4
rep 3 hdp TA-p8-n250 basketball 8 1 250 16
rep 3 hdp TB-p8-n62 basketball 8 1 62 20
rep 3 hdp TB-p8-n45 basketball 8 1 45 20
hhy W-HT-f2b4 basketball 2 4 4
rep 3 hhy HT-f2b4 basketball 2 4 20
rep 3 hhy HT-f4b2 basketball 4 2 20
rep 3 hdp TA-p8-n164 basketball 8 1 164 16
hnode end
job_finish
