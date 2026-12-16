"""experiments/mgpu/handoff.py without evaluation, printing one line per finished frame.

Same options and same schedule as mgpu/bench/handoff_skip.py (timing only). handoff.py writes its
result only when all frames are done, so the extra lines are what is left of a run that was killed.
"""
from pathlib import Path
import signal
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.mgpu import handoff
from experiments.mgpu.bench import handoff_skip


class ReportingTrainer(handoff_skip.SkipTrainer):
    def finish(self, state, views, frame, save_dir):
        print(f"H100_FRAME frame={frame} t={time.time():.3f}", flush=True)
        return super().finish(state, views, frame, save_dir)


if __name__ == "__main__":
    # Spawned workers unpickle the trainer class by module name, not from __main__.
    from experiments.h100 import handoff_run

    signal.signal(signal.SIGTERM, handoff.terminate)
    config = handoff_skip.parse_args()
    print(handoff.launch(config, handoff_run.ReportingTrainer), flush=True)
