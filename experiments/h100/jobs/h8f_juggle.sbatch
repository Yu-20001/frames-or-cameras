#!/bin/bash
# Eight H100, juggle (same steps as h8_juggle, with a raised thread limit): camera 8x250 (A), 8x31 (B); frame 500/62 d2d; mixed f2b4 (new cell); last 8x141.
#SBATCH -J ppf-h8f_juggle
#SBATCH -p dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH -o h8f_juggle_%j.log
G=8
# Thread limit: h8_basketball failed in every camera and mixed step with "can't start new
# thread": the job inherits a soft RLIMIT_NPROC of 2048 (threads per user, hard 8253439), and
# 8 compiled ranks need more. Raise the soft limit to 16384 (4x margin over what 4 GPUs needed); nothing else changes.
ulimit -Su 16384
echo "=== nproc soft $(ulimit -Su) hard $(ulimit -Hu)"
source "${SLURM_SUBMIT_DIR:-$(pwd)}/h100/target_lib.sh"
job_init h8f_juggle 8
d3_dir juggle
hnode start
hdp W-TA-p8-n250 juggle 8 1 250 4
rep 3 hdp TA-p8-n250 juggle 8 1 250 16
rep 3 hdp TB-p8-n31 juggle 8 1 31 20
hho W-D-w8 juggle 8 500 62 4
rep 3 hho D-w8-L62-long juggle 8 500 62 48
hhy W-HT-f2b4 juggle 2 4 4
rep 3 hhy HT-f2b4 juggle 2 4 20
rep 3 hdp TA-p8-n141 juggle 8 1 141 16
hnode end
job_finish
