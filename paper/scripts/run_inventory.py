"""Where each file of the target runs is used: walks figures/targets.json and lists, for every file
under the new result folders and the g0 seed files, the places (video, section of the JSON) that cite it.

    experiments/g0/.venv/bin/python paper/scripts/run_inventory.py [out.md]

The places are the keys of targets.json that hold the path; TABLE names the table or text each key feeds.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ["experiments/mgpu/results/modal_20261204_tgt", "experiments/mgpu/results/local_1204_hwq"]
SEED_FILES = "experiments/g0/results/*/*_s[0-9]*.json"
TABLE = {
    "settings": "Table 1 / appendix settings (tab:targets, tab:tgt-settings)",
    "direct": "Table 2 (tab:direct) and the window sentences",
    "targets": "Table 1 rows and baselines (tab:targets, tab:main)",
    "view_sensitivity": "appendix view-count table (tab:view-sensitivity)",
    "view_batches": "appendix view-count table (tab:view-sensitivity)",
    "sequential_times": "single-GPU sequential baseline (Table 1 baseline row)",
    "delta_sensitivity": "appendix margin table (tab:delta)",
    "seed_spread": "appendix seed table (tab:seed-spread)",
    "frame_stalls": "stall sentences (Conclusion, appendix B)",
    "sequential_curve": "single-GPU quality curve",
    "efficiency": "efficiency table (tab:efficiency)",
    "slow_repeats": "slow-repeat note",
}


def walk(node, trail, path, hits):
    if isinstance(node, dict):
        for key, value in node.items():
            walk(value, trail + [key], path, hits)
    elif isinstance(node, list):
        for value in node:
            walk(value, trail, path, hits)
    elif isinstance(node, str) and node and (node == path or path in node or node.rsplit("/", 1)[0] == path):
        hits.add(trail[0] if trail else "")


def files():
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*")):
            skip = path.name in ("env.json", "launch.json", "status.json") or "_L-head" in path.name \
                or "_L-tail" in path.name or "_W-" in path.name  # calibration and warm-up jobs: not rows
            if path.suffix == ".json" and not skip:
                yield path.relative_to(ROOT).as_posix()
    for path in sorted(ROOT.glob(SEED_FILES)):
        yield path.relative_to(ROOT).as_posix()


def main():
    data = json.loads((ROOT / "paper/figures/targets.json").read_text())
    lines = ["| file | feeds |", "|---|---|"]
    for path in files():
        parent = path.rsplit("/", 1)[0]
        hits = set()
        for scene, body in data.items():
            places = set()
            walk(body, [], path, places)
            hits |= {f"{scene}:{p}" for p in places}
        feeds = "; ".join(sorted({f"{h.split(':')[0]} {TABLE.get(h.split(':')[1], h.split(':')[1])}" for h in hits}))
        lines.append(f"| `{path.removeprefix('experiments/')}` | {feeds or 'not cited (log/other)'} |")
    text = "\n".join(lines) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
