# H100 timing runs (Slurm)

The job scripts repeat the target-B schedules three times each on one host with up to eight H100 GPUs.
They measure time only. Frame workers use direct GPU handoffs.

## Build and run

The scripts expect the environment at `experiments/env` and must be submitted from `experiments/`.

1. Build the environment, in one of two ways:
   - On a machine where you may compile: `TORCH_CUDA_ARCH_LIST=9.0 bash scripts/setup.sh`.
   - For a cluster without internet access or with glibc 2.28: run `bash experiments/h100/build_env.sh` elsewhere. Copy `h100_env.tar.gz` to the folder that contains this repository. The first job unpacks it.
2. Fit the first frame of each video (`experiments/g0/out/<video>/frame0.pt`, see the main README).
3. Submit. Change the partition (`-p dev`) and add your account:

```bash
cd experiments
sbatch -A <account> h100/jobs/h0_smoke.sbatch        # compiles the rasterizer and checks two GPUs
sbatch -A <account> h100/jobs/h4_basketball.sbatch
```

| Job | GPUs | Content |
|---|---|---|
| `h1_*` | 1 | single-GPU baselines |
| `h4_*`, `h4b_borderline` | 4 | camera, frame and mixed splits; schedules near the quality threshold |
| `h8_basketball`, `h8f_*` | 8 | camera, frame and mixed splits |

With eight compiled ranks, the default soft limit of 2,048 threads was too low on our cluster.
The camera and mixed steps of `h8_basketball` failed for that reason. `h8f_basketball` repeats them with a higher limit, and `h8f_juggle` includes the fix.

Set `BACKEND=gloo LOCAL_ONE_GPU=1` and run a job script with `bash` to rehearse it on one GPU.

## Results

`python experiments/h100/h100tab.py experiments/h100/results` prints the median and the spread of the repeats.
`python paper/scripts/h100_recv.py` prints the handoff times.
Each result folder has `status.tsv` (exit code and seconds per step), `gpus.csv`, and one JSON file per run in `d3/<video>/`.
