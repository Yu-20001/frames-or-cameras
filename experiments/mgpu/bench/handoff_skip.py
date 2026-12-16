"""Timing-only handoff: the existing schedule with neither evaluation nor saving.

Takes the handoff.py options; --eval accepts only "skip". Training and handoff are
handoff.launch unchanged. Only DynamicTrainer.finish is replaced by a no-op, and the
result records config.eval = "skip". handoff.py still logs an eval_end event of
about 0 ms because there is no save directory.
"""

import argparse
from pathlib import Path
import signal
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.mgpu import handoff


class SkipFinish:
    def finish(self, state, views, frame, save_dir):
        return {}


class SkipTrainer(SkipFinish, handoff.DynamicTrainer):
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--eval", choices=("skip",), default="skip")
    _, rest = parser.parse_known_args(argv)
    # handoff.py has no "skip" choice; parse with "none", then record what really runs.
    config = handoff.parse_args([*rest, "--eval", "none"])
    config.eval = "skip"
    return config


def launch(config, trainer_factory=SkipTrainer):
    return handoff.launch(config, trainer_factory)


if __name__ == "__main__":
    # Spawned workers unpickle the trainer class by module name, not from __main__.
    from experiments.mgpu.bench import handoff_skip

    signal.signal(signal.SIGTERM, handoff.terminate)
    print(handoff_skip.launch(handoff_skip.parse_args()), flush=True)
