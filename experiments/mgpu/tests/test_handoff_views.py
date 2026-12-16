"""Check CPU decoding in pytest and exact CUDA views with python -m."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from experiments.mgpu.handoff import decode_train_views, upload_train_views


def test_decode_stays_on_cpu_and_preserves_rng(tmp_path):
    (tmp_path / "tiny" / "ims").mkdir(parents=True)
    (tmp_path / "tiny" / "seg").mkdir()
    rgb = np.arange(256, dtype=np.uint8).reshape(16, 16).repeat(3, axis=1).reshape(16, 16, 3)
    mask = rgb[:, :, 0] % 2
    Image.fromarray(rgb).save(tmp_path / "tiny" / "ims" / "cam.png")
    Image.fromarray(mask).save(tmp_path / "tiny" / "seg" / "cam.png")

    rng = random.getstate()
    torch_rng = torch.random.get_rng_state()
    with ThreadPoolExecutor(max_workers=1) as pool:
        [(im, seg)] = pool.submit(decode_train_views, tmp_path, "tiny", 0,
                                  {"fn": [["cam.png"]]}).result()
    assert random.getstate() == rng
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    assert im.device.type == seg.device.type == "cpu"
    assert im.dtype == seg.dtype == torch.uint8
    assert torch.equal(im, torch.from_numpy(rgb))
    assert torch.equal(seg, torch.from_numpy(mask))


def check_gpu_views(seq, frames):
    from experiments.g0 import g0

    with (Path(g0.DATA) / seq / "train_meta.json").open() as stream:
        g0.META = {"train": json.load(stream)}

    def assert_same(actual, expected, label):
        if isinstance(expected, torch.Tensor):
            assert actual.device == expected.device and actual.dtype == expected.dtype, label
            assert torch.equal(actual, expected), label
            return 1
        assert actual == expected, label
        return 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        for frame in frames:
            future = pool.submit(decode_train_views, g0.DATA, seq, frame, g0.META["train"])
            actual = upload_train_views(g0, frame, future.result(), torch.device("cuda"))
            expected = g0.load_views(seq, frame, "train")
            assert len(actual) == len(expected)
            tensors = 0
            for view, reference in zip(actual, expected):
                assert view.keys() == reference.keys()
                assert view["cam"]._fields == reference["cam"]._fields
                for key in reference["cam"]._fields:
                    tensors += assert_same(getattr(view["cam"], key), getattr(reference["cam"], key),
                                           (frame, reference["id"], "cam", key))
                for key in ("im", "id", "seg"):
                    tensors += assert_same(view[key], reference[key], (frame, reference["id"], key))
            print(f"frame {frame}: {len(actual)} views, {tensors} tensors equal", flush=True)


if __name__ == "__main__":
    check_gpu_views("basketball", range(1, 6))
