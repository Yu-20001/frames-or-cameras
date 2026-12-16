"""Check camera and regularizer losses against the original training loss."""

import argparse
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g0 import g0
from experiments.mgpu.dp import DEFAULT_OUT, load_sequence
from experiments.mgpu.losses import (
    COMPILE_MODE, gaussian_indices, image_loss, regularizer, regularizer_shard,
)

GRAD_KEYS = ("means3D", "unnorm_rotations", "rgb_colors")


def measure(loss, params):
    return (loss.detach(), *torch.autograd.grad(loss, [params[key] for key in GRAD_KEYS]))


def measure_shards(reg, params, variables, indices, ranks):
    # Accumulate one backward at a time to keep the whole check within one GPU.
    total = measure(reg(params, variables, *indices, 0, ranks), params)
    for rank in range(1, ranks):
        shard = measure(reg(params, variables, *indices, rank, ranks), params)
        total = tuple(acc + new for acc, new in zip(total, shard))
    return total


def compare(label, candidate, reference):
    errors = [((new - ref).norm() / ref.norm()).item() for new, ref in zip(candidate, reference)]
    print(f"{label}: " + " ".join(f"{name}_rel={error:.3e}"
                                for name, error in zip(("loss", *GRAD_KEYS), errors)), flush=True)
    return errors[0] < 1e-5 and all(error < 1e-3 for error in errors[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="basketball")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    f0 = load_sequence(args.seq, DEFAULT_OUT, 0)
    initial = f0["snap"]
    ref = g0.light_of(initial)
    params, variables, _ = g0.start_frame(f0, initial, ref, ref)
    view = g0.load_views(args.seq, 1, "train")[0]
    indices = gaussian_indices(params)
    torch.manual_seed(0)
    with torch.no_grad():
        params["means3D"].add_(1e-3 * torch.randn_like(params["means3D"]))
        params["unnorm_rotations"].add_(1e-2 * torch.randn_like(params["unnorm_rotations"]))
        params["rgb_colors"].add_(1e-2 * torch.randn_like(params["rgb_colors"]))

    original_vars = dict(variables, max_2D_radius=variables["max_2D_radius"].clone())
    upstream_loss, original_vars = g0.d3.get_loss(params, view, original_vars, False)
    upstream = measure(upstream_loss, params)
    combined = measure(image_loss(params, view, variables) + regularizer(params, variables, *indices), params)
    results = [compare("image + full vs upstream", combined, upstream)]
    for key in ("max_2D_radius", "seen"):
        if not torch.equal(variables[key], original_vars[key]):
            raise AssertionError(f"Image loss did not match upstream {key}")

    full = measure(regularizer(params, variables, *indices), params)
    for ranks in (2, 3, 8):
        sharded = measure_shards(regularizer_shard, params, variables, indices, ranks)
        results.append(compare(f"{ranks} eager shards vs full", sharded, full))

    compiled = torch.compile(regularizer, mode=COMPILE_MODE)
    compiled_full = measure(compiled(params, variables, *indices), params)
    results.append(compare("compiled full vs eager full", compiled_full, full))
    compiled = torch.compile(regularizer_shard, mode=COMPILE_MODE)
    compiled_shards = measure_shards(compiled, params, variables, indices, 2)
    results.append(compare("2 compiled shards vs eager full", compiled_shards, full))
    if not all(results):
        raise AssertionError("Loss or gradient error exceeded tolerance")
    print("CHECK_LOSSES_OK")


if __name__ == "__main__":
    main()
