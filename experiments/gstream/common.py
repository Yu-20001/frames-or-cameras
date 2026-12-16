"""Shared setup: puts the read-only third_party/3DGStream on sys.path; the other scripts import from here."""
import json, os, subprocess, sys
from argparse import ArgumentParser

sys.dont_write_bytecode = True                      # third_party is read-only: not even __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = f"{HERE}/third_party/3DGStream"
SUITE = f"{REPO}/test/flame_steak_suite"
sys.path.insert(0, REPO)

import commentjson, torch
from arguments import ModelParams, OptimizationParams, PipelineParams


DATA = f"{HERE}/data/flame_steak"


def load_args(**override):
    """Read the authors' flame_steak cfg_args.json; return (lp, op, pp, args) with third-party paths made absolute."""
    parser = ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args([])
    cfg = json.load(open(f"{SUITE}/cfg_args.json"))
    for k, v in cfg.items():
        if k not in ("output_path", "source_path", "model_path", "video_path", "debug_from"):
            setattr(args, k, v)
    args.debug_from = -1
    args.model_path = f"{SUITE}/flame_steak_init"
    args.ntc_conf_path = f"{REPO}/{cfg['ntc_conf_path']}"
    args.ntc_path = f"{REPO}/{cfg['ntc_path']}"
    for k, v in override.items():
        setattr(args, k, v)
    return lp, op, pp, args


def load_config(**override):
    """Same, but return the extracted (dataset, opt, pipe, args)."""
    lp, op, pp, args = load_args(**override)
    return lp.extract(args), op.extract(args), pp.extract(args), args


def gpu_info():
    """GPU name and the number of other compute processes on it (tells whether the timing is clean)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return torch.cuda.get_device_name(0), len([p for p in out if int(p) != os.getpid()])
