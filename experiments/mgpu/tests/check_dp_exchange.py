"""GPU check: dp's loader views equal g0.load_views element by element.

Run:
  python experiments/mgpu/tests/check_dp_exchange.py --ranks 2 --frames 1 2
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.mgpu import dp  # noqa: E402


def same(actual, expected, label):
    if isinstance(expected, torch.Tensor):
        assert actual.device == expected.device and actual.dtype == expected.dtype, label
        assert torch.equal(actual, expected), label
        return 1
    assert actual == expected, label
    return 0


def run_rank(rank, args):
    from experiments.g0 import g0

    torch.cuda.set_device(0)
    store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]))
    dist.init_process_group(args.backend, store=store, rank=rank, world_size=args.ranks)
    g0.META = {}
    for split in ("train", "test"):
        with (Path(g0.DATA) / args.seq / f"{split}_meta.json").open() as stream:
            g0.META[split] = json.load(stream)
    args.prefetch = not args.no_prefetch
    loader = dp.make_loader(args, rank, 0)
    for frame in args.frames:
        loader.submit(frame)
        views = loader.get(frame)
        expected = g0.load_views(args.seq, frame, "train")
        assert len(views) == len(expected)
        tensors = 0
        for view, reference in zip(views, expected):
            assert view.keys() == reference.keys()
            assert view["cam"]._fields == reference["cam"]._fields
            for key in reference["cam"]._fields:
                tensors += same(getattr(view["cam"], key), getattr(reference["cam"], key), (frame, "cam", key))
            for key in ("im", "id", "seg"):
                tensors += same(view[key], reference[key], (frame, reference["id"], key))
        if rank == 0:
            print(f"frame {frame}: {len(views)} views, {tensors} tensors equal "
                  f"(ranks={args.ranks}, backend={args.backend}, prefetch={args.prefetch})", flush=True)
    loader.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="basketball")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--backend", default="gloo")
    parser.add_argument("--frames", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--no-prefetch", action="store_true")
    args = parser.parse_args()
    store = dp.open_rendezvous()
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = dp.MASTER_ADDR, str(store.port)
    mp.spawn(run_rank, args=(args,), nprocs=args.ranks, join=True)
