# A100 timing runs

`matrix.py` lists the commands of every run set, `run_matrix.py` executes one set on the local machine, and `modal_app.py` does so on [Modal](https://modal.com).

```bash
# list the commands and the estimated time, without running anything
python experiments/mgpu/bench/run_matrix.py --plan tgt --gpus 8 --seq basketball --dry-run
# run a set on a machine with eight A100 80GB GPUs
python experiments/mgpu/bench/run_matrix.py --plan tgt --gpus 8 --seq basketball --out results_tgt
```

| `--plan` | Paper |
|---|---|
| `tgt` | fixed-target runs: Tables 1–3 |
| `p0`, `p0prof` | repeated runs and per-rank profile |
| `full`, `second`, `repeat` | exploratory sweep |
| `smoke` | two GPUs, a few frames |

- `p0` and `tgt` refuse to start unless every GPU is an A100 with 80 GB.
- `--only <prefix>` selects runs by name. A finished run is skipped when the command is repeated.
- The folder for `--out` gets `<video>/frame0.pt` as a link to `experiments/g0/out/<video>/frame0.pt`, so run `g0.py` for that video first.
- Names: `TA`/`TB` camera split at target A/B, `TA-w`, `TB-w`, `CT-w` frame split, `HT` mixed split (time), `H` mixed split (quality), `E-p1-v<V>` one GPU with `V` cameras per step, `S-seq` and `C-seq` sequential, `L-` calibration load, `W-` warm-up (not analyzed).

## Modal

Running on Modal costs money. The header of `modal_app.py` shows how to upload the data and start a run.
For example, after the upload:

```bash
modal run --detach experiments/mgpu/bench/modal_app.py::p0g8 --plan tgt --run-name tgt --seq basketball
```
