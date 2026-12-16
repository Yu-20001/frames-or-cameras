"""Import check of one of the two pipelines (run inside a job, never on the login node).

usage: check_imports.py d3dgs|taogs
Both pipelines have a package named diff_gaussian_rasterization; each must get its own.
"""
import os
from pathlib import Path
import sys

EXPERIMENTS = Path(__file__).resolve().parents[1]


def main(pipeline):
    sys.dont_write_bytecode = True
    if pipeline == "d3dgs":
        sys.path.insert(0, str(EXPERIMENTS.parent))
        from experiments.g0 import g0  # noqa: F401  (adds the w-depth rasterizer to the path)
        import torch
        import open3d  # noqa: F401
        import diff_gaussian_rasterization as rasterizer

        assert "w-depth" in str(Path(rasterizer.__file__).resolve()), rasterizer.__file__
        from experiments.mgpu import dp, handoff, losses  # noqa: F401
    elif pipeline == "taogs":
        taogs = Path(os.environ.get("TAOGS_ROOT") or EXPERIMENTS / "taogs" / "third_party" / "TaoGS").resolve()
        os.chdir(taogs)
        sys.path.insert(0, str(taogs))
        import torch
        import diff_gaussian_rasterization._C
        import simple_knn._C  # noqa: F401
        import fused_ssim  # noqa: F401
        import scene  # noqa: F401
        import train  # noqa: F401
        rasterizer = diff_gaussian_rasterization
        assert "w-depth" not in str(Path(rasterizer.__file__).resolve()), rasterizer.__file__
    else:
        raise SystemExit("usage: check_imports.py d3dgs|taogs")
    assert torch.cuda.is_available(), "no CUDA device"
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    probe = torch.ones(8, device="cuda").sum().item()
    assert probe == 8
    print(f"H100_IMPORT_OK {pipeline}: torch {torch.__version__}, {len(names)} GPU(s) {names}, "
          f"rasterizer {rasterizer.__file__}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
