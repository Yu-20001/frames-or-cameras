"""Benchmark commands and estimates, with no training dependencies."""

from itertools import product
from math import ceil


SEQ = "basketball"
SEQUENCES = (SEQ, "football", "juggle", "tennis")
GPU_COUNTS = (1, 2, 4, 8)
# Plans that share the p0 containers: 80 GB A100 check, fixed loads, run order.
P0_PLANS = ("p0", "p0prof", "tgt")
PLANS = ("smoke", "full", "calib", "h100", "second", "repeat", *P0_PLANS)
P0_SEQUENCES = (SEQ, "juggle")

# tgt, target B (test quality only): dp steps per scene and GPU count. With one GPU
# each entry becomes E-p1-v8-n<steps> and E-p1-v4-n<steps>. Job ids, commands and
# estimates all follow from this table.
TGT_B_STEPS = {
    "basketball": {1: (45,), 4: (45,), 8: (45, 31)},
    "juggle": {1: (31,), 4: (31,), 8: (31, 16)},
}
# tgt, target A: single-card multi-view baselines per scene, (views, steps). The step
# counts are the interpolated values from the appendix view-sensitivity table.
TGT_A_VIEW_BASELINES = {
    "basketball": ((4, 295), (8, 164)),
    "juggle": ((8, 141), (4, 325)),
}
# tgt multi-GPU repeats of target A dp, target A handoff and target B dp.
TGT_REPEATS = {4: (2, 2, 2), 8: (3, 2, 2)}
TGT_WARMUP_FRAMES = 4
TGT_WARMUP_PREFIXES = ("TA-p", "TB-p", "Q-p")
TGT_HANDOFF_WARMUP_PREFIXES = ("CT-w", "TB-w", "Q-w", "D-w")

# tgt estimates: every one is derived (basis "estimate") from the A100-80GB P0 runs
# under results/modal_20261128_p0*/ (status.json seconds and per-run timing).
# One-card dp seconds per step by views: P0 has 1 (about 0.021), 4 (0.065) and
# 8 (0.122) on basketball; 2 is interpolated.
TGT_DP1_STEP_S = {2: 0.036, 4: 0.065, 8: 0.122}
TGT_DP_STEP_S = 0.020  # dp on 4 or 8 ranks, one view per rank
TGT_HANDOFF_STEP_S = {1: 0.021, 4: 0.022, 8: 0.022}
# Warm job seconds outside the trained frames (process start, data, checkpoint).
TGT_DP_OVERHEAD_S = {1: 15, 4: 18, 8: 28}
TGT_HANDOFF_OVERHEAD_S = {1: 12, 4: 17, 8: 29}
# Extra for the first compile of a script in a container (P0: about 55-90 s).
TGT_COLD_S = 65

# p0 estimates in seconds: (basketball, juggle, basis). "measured" is a status.json
# time of the same job definition for that sequence, on A100-40GB, under
# results/modal_2026112{5,6}/. "estimate" is derived from related measurements or the
# other sequence. Keys without -r<k> are the first repeat (cold compile cache);
# "+" keys are later repeats in the same container.
P0_SECONDS = {
    # calib-p1 (13 frames x 62 steps, cold compile) took 86.1-115.7 s.
    "L-head": (95, 95, "estimate"),
    # T-p1 (20 frames, warm compile) took 37.5-41.3 s.
    "L-tail": (35, 35, "estimate"),
    # bench2-e, bench2-jg
    "E-p1-v4": (100, 83, "measured"),
    "E-p1-v8": (173, 147, "measured"),
    # bench2-d, bench2-jg
    "D-p1-n62": (95, 173, "measured"),
    # bench2-c, bench2-jg; juggle n125 and n500 reuse basketball.
    "C-seq-n125": (146, 146, ("measured", "estimate")),
    "C-seq-n250": (116, 101, "measured"),
    "C-seq-n500": (215, 215, ("measured", "estimate")),
    # T-p4 cold: bench4-t 97.5 s, bench4-rep1 99.9 s. Warm: bench4-jg 40.3 s.
    "T-p4": (100, 100, ("measured", "estimate")),
    "T-p4+": (45, 41, ("estimate", "measured")),
    # C-w4-L125 (50 frames): 221.9 / 191.7 s, minus 30 frame intervals; warm also
    # drops about 55 s of compile.
    "CT-w4-L125": (140, 140, "estimate"),
    "CT-w4-L125+": (85, 85, "estimate"),
    # No Modal measurement of hybrid: compiled startup plus about 22 ms per step.
    "HT-f2b2": (130, 130, "estimate"),
    "HT-f2b2+": (75, 75, "estimate"),
    "H-f2b2": (140, 140, "estimate"),
    # T-p8 cold: bench8-t 149.1 s. Warm: bench8-jg 61.2 s.
    "T-p8": (150, 150, ("measured", "estimate")),
    "T-p8+": (62, 62, ("estimate", "measured")),
    # C-w8-L62 (50 frames): 210.3 / 162.0 s, minus 30 frame intervals.
    "CT-w8-L62": (160, 160, "estimate"),
    "CT-w8-L62+": (90, 90, "estimate"),
    "HT-f2b4": (150, 150, "estimate"),
    "HT-f2b4+": (85, 85, "estimate"),
    "HT-f4b2": (160, 160, "estimate"),
    "HT-f4b2+": (95, 95, "estimate"),
    "H-f2b4": (150, 150, "estimate"),
    "H-f4b2": (160, 160, "estimate"),
    # Profiling synchronizes every segment. B-p8 (50 frames, synchronous loading)
    # took 341.2 s and is the reference for the no-prefetch runs.
    "T-p8-prof-pf": (170, None, "estimate"),
    "T-p8-prof-pf+": (90, None, "estimate"),
    "T-p8-prof-nopf": (150, None, "estimate"),
    "T-p8-prof-nopf+": (150, None, "estimate"),
}


def tgt_dp_estimate(gpus, views, steps, frames):
    step_s = TGT_DP1_STEP_S[views] if gpus == 1 else TGT_DP_STEP_S
    return TGT_DP_OVERHEAD_S[gpus] + (frames - 1) * (steps * step_s + 0.05)


def tgt_handoff_estimate(workers, steps, release, frames):
    step_s = TGT_HANDOFF_STEP_S[workers]
    if workers == 1:
        return TGT_HANDOFF_OVERHEAD_S[1] + (frames - 1) * (steps * step_s + 0.1)
    # P0 CT-w8-L62 lost about 0.5 s per frame beyond L steps; CT-w4-L125 about 0.1 s.
    interval = max(release, steps / workers) * step_s + (0.5 if release < 100 else 0.1)
    return TGT_HANDOFF_OVERHEAD_S[workers] + steps * step_s + (frames - 2) * interval


def with_warmup(entries):
    """Insert the tgt warm-up for the selected jobs of one launch.

    It repeats the first selected multi-GPU dp or handoff job for a few frames, right
    after the first load, so that job does not compile cold. A selection whose first
    such job is not one of these (TA-w, one-card) gets none.
    """
    first = next((entry for entry in entries
                  if entry["id"].startswith((*TGT_WARMUP_PREFIXES,
                                             *TGT_HANDOFF_WARMUP_PREFIXES))), None)
    if first is None:
        return entries
    job_id = f"W-{first['id']}"
    cmd = list(first["cmd"])
    at = cmd.index("--frames") + 1
    frames = cmd[at]
    cmd[at] = str(TGT_WARMUP_FRAMES)
    cmd[cmd.index("--tag") + 1] = f"_{job_id}"
    stem = first["out"].removesuffix(f"_{frames}_{first['id']}.json")
    if first["id"].startswith(TGT_HANDOFF_WARMUP_PREFIXES):
        estimate = TGT_COLD_S + tgt_handoff_estimate(
            first["gpus"], int(cmd[cmd.index("--N") + 1]), int(cmd[cmd.index("--L") + 1]),
            TGT_WARMUP_FRAMES)
    else:
        steps = int(cmd[cmd.index("--steps") + 1])
        estimate = TGT_COLD_S + tgt_dp_estimate(first["gpus"], 1, steps, TGT_WARMUP_FRAMES)
    # every_launch: a resumed launch starts a new container, so warm up again.
    warmup = {**first, "id": job_id, "cmd": cmd, "est_s": ceil(estimate),
              "out": f"{stem}_{TGT_WARMUP_FRAMES}_{job_id}.json", "every_launch": True}
    return [entries[0], warmup, *entries[1:]]


def plan(name, gpus, seq=SEQ):
    """Return jobs with paths relative to the output root.

    Jobs are in ascending GPU count, except the p0 plans and tgt, which are in run
    order and hold only the jobs of the container with exactly that many GPUs. The
    tgt warm-up depends on the selected jobs and is added by with_warmup.
    """
    if name not in PLANS or gpus < 1:
        raise ValueError("expected a known plan and a positive GPU count")
    if seq not in SEQUENCES:
        raise ValueError(f"expected a sequence from {SEQUENCES}")

    def job(job_id, script, count, frames, flags, filename, estimate, seed):
        if seed is not None:
            flags.extend(["--seed", str(seed)])
        return {
            "id": job_id,
            "cmd": [
                "python", f"mgpu/{script}.py", "--seq", seq, "--frames", str(frames),
                *flags, "--devices", ",".join(map(str, range(count))),
                "--tag", f"_{job_id}",
            ],
            "gpus": count,
            "est_s": ceil(estimate),
            "out": f"{seq}/{filename}_{frames}_{job_id}.json",
        }

    def dp(job_id, ranks, frames, steps, reg="shard", compiled=False, profile=False, adam="none",
           views_per_rank=1, *, seed=None, evaluation=None):
        flags = ["--ranks", str(ranks), "--steps", str(steps), "--reg", reg, "--backend", "nccl"]
        filename = f"dp_b{ranks * views_per_rank}N{steps}"
        if views_per_rank > 1:
            flags.extend(["--views-per-rank", str(views_per_rank)])
            filename += f"_r{ranks}v{views_per_rank}"
        filename += f"_{reg}"
        if compiled:
            flags.append("--compile")
            filename += "_c"
        if profile:
            flags.append("--profile")
        if evaluation:
            flags.extend(["--eval", evaluation])
        if adam != "none":
            flags.extend(["--adam", adam])
            filename += f"_adam{adam}"
        # results/modal_20261125/smoke2-trial, two A100-SXM4-40GB cards:
        # 87.4 s compiled (52.5 s compile, 22.5 ms/step), 11.0 s single-card eager
        # (32.8 ms/step). Budget 30/40 ms per step and 54 s for cold compile.
        # After compile, steps and 1 s per trained frame, the smoke overheads
        # were about 31 s and 8 s respectively. Budget 31 s and 12 s.
        startup, step_s = (31 + 54, 0.030) if compiled else (12, 0.040)
        if views_per_rank > 1:
            # Budget 40 ms for each serial camera, retaining the compile startup.
            step_s = 0.040 * views_per_rank
        estimate = startup + (frames - 1) * (steps * step_s + 1)
        return job(job_id, "dp", ranks, frames, flags, filename, estimate, seed)

    def handoff(job_id, workers, frames, steps, release, evaluation, *, sequential=False,
                compiled=False, seed=None, transport="queue"):
        flags = ["--workers", str(workers), "--N", str(steps), "--L", str(release),
                 "--eval", evaluation]
        # The same A100 smoke measured 24.0 s for w2 and 39.5 ms/step.
        # After the first frame, release slots and worker reuse bound throughput.
        # At 180 pipeline steps, 24.0 - 0.0395 * 180 - 5 s I/O/eval is about 12 s.
        # Budget 50 ms/step, 1 s per trained frame and 15 s startup including warmup.
        pipeline_steps = steps + (frames - 2) * max(release, steps / workers)
        filename = f"ho_N{steps}L{release}_w{workers}"
        if sequential:
            flags.append("--sequential")
            pipeline_steps = (frames - 1) * steps
            filename = f"seq_N{steps}_w1"
        if compiled:
            flags.append("--compile")
            filename += "_c"
        if transport == "d2d":
            # handoff.py names its result file without the transport, and run_matrix
            # looks for exactly that file, so the name stays; the job id (in the tag)
            # keeps a d2d job from colliding with a queue job of the same parameters.
            flags.extend(["--transport", "d2d"])
        startup, step_s = (15 + 60, 0.035) if compiled else (15, 0.050)
        estimate = startup + step_s * pipeline_steps + (frames - 1)
        return job(job_id, "handoff", workers, frames, flags, filename, estimate, seed)

    def hybrid(job_id, groups, batch, frames, evaluation):
        release = 62
        steps = release * groups
        flags = ["--groups", str(groups), "--ranks-per-group", str(batch),
                 "--N", str(steps), "--L", str(release), "--reg", "shard",
                 "--compile", "--backend", "nccl", "--eval", evaluation]
        # Use compiled DP startup and compiled handoff step cost as a planning estimate.
        pipeline_steps = steps + (frames - 2) * release
        estimate = 85 + 0.035 * pipeline_steps + (frames - 1)
        filename = f"hy_N{steps}L{release}_f{groups}b{batch}_shard_c"
        return job(job_id, "hybrid", groups * batch, frames, flags, filename, estimate, None)

    def estimated(entry, key):
        column = P0_SEQUENCES.index(seq)
        basis = P0_SECONDS[key][2]
        return {**entry, "est_s": P0_SECONDS[key][column],
                "basis": basis if isinstance(basis, str) else basis[column]}

    def load(job_id):
        # Fixed one-card load, about 10 s of training steps, run first and last in
        # every launch that measures anything. Frame 1 is excluded from ms_per_step.
        entry = dp(job_id, 1, 6, 100, compiled=True, evaluation="skip")
        return {**estimated(entry, job_id), "every_launch": True}

    def p0_jobs():
        if seq not in P0_SEQUENCES or (name == "p0prof" and (seq != SEQ or gpus != 8)):
            return []
        if name == "p0" and gpus == 1:
            jobs = [estimated(dp(f"E-p1-v{views}", 1, 20, 62, compiled=True,
                                 views_per_rank=views), f"E-p1-v{views}") for views in (4, 8)]
            jobs.append(estimated(dp("D-p1-n62", 1, 50, 62, compiled=True), "D-p1-n62"))
            for steps, frames in ((125, 50), (250, 20), (500, 20)):
                job_id = f"C-seq-n{steps}"
                jobs.append(estimated(handoff(job_id, 1, frames, steps, steps, "none",
                                              sequential=True, compiled=True), job_id))
        elif name == "p0prof":
            jobs = []
            for repeat, (label, flags) in product((1, 2), (("pf", []), ("nopf", ["--no-prefetch"]))):
                key = f"T-p8-prof-{label}"
                entry = dp(f"{key}-r{repeat}", 8, 20, 62, compiled=True, profile=True,
                           evaluation="skip")
                at = entry["cmd"].index("--devices")
                entry["cmd"][at:at] = flags
                jobs.append(estimated(entry, key + "+" * (repeat > 1)))
        elif gpus in (4, 8):
            layouts = ((2, 2),) if gpus == 4 else ((2, 4), (4, 2))
            jobs = []
            for repeat in (1, 2, 3):
                def add(entry, key):
                    jobs.append(estimated(entry, key + "+" * (repeat > 1)))

                add(dp(f"T-p{gpus}-r{repeat}", gpus, 20, 62, compiled=True, evaluation="skip"),
                    f"T-p{gpus}")
                release = 500 // gpus
                key = f"CT-w{gpus}-L{release}"
                entry = handoff(f"{key}-r{repeat}", gpus, 20, 500, release, "skip", compiled=True)
                # handoff.py cannot skip evaluation; the bench wrapper can.
                entry["cmd"][1] = "mgpu/bench/handoff_skip.py"
                add(entry, key)
                for groups, batch in layouts:
                    key = f"HT-f{groups}b{batch}"
                    add(hybrid(f"{key}-r{repeat}", groups, batch, 20, "skip"), key)
            for groups, batch in layouts:
                job_id = f"H-f{groups}b{batch}"
                jobs.append(estimated(hybrid(job_id, groups, batch, 50, "none"), job_id))
        else:
            return []
        # Plan order is the run order: repeats rotate, so do not sort by GPU count.
        return [load("L-head"), *jobs, load("L-tail")]

    def tgt_jobs():
        if seq not in P0_SEQUENCES or gpus not in (1, *TGT_REPEATS):
            return []

        def timed(entry, estimate):
            return {**entry, "est_s": ceil(estimate), "basis": "estimate"}

        def tgt_dp(job_id, ranks, views, steps, frames, evaluation="skip"):
            entry = dp(job_id, ranks, frames, steps, compiled=True, views_per_rank=views,
                       evaluation=evaluation)
            return timed(entry, tgt_dp_estimate(ranks, views, steps, frames))

        def tgt_handoff(job_id, workers, steps, release, frames, *, sequential=False,
                        evaluation="skip", transport="queue"):
            entry = handoff(job_id, workers, frames, steps, release, evaluation,
                            sequential=sequential, compiled=True, transport=transport)
            if evaluation == "skip":
                # handoff.py cannot skip evaluation; the bench wrapper can.
                entry["cmd"][1] = "mgpu/bench/handoff_skip.py"
            return timed(entry, tgt_handoff_estimate(workers, steps, release, frames))

        if gpus == 1:
            jobs = [tgt_handoff(f"S-seq-n{steps}", 1, steps, steps, frames, sequential=True)
                    for steps, frames in ((2000, 6), (1000, 8))]
            if seq == "basketball":
                # Measured single-card baseline for target B (151 steps, 20 frames).
                jobs.append(tgt_handoff("S-seq-n151", 1, 151, 151, 20, sequential=True))
                jobs.append(tgt_handoff("S-seq-n163", 1, 163, 163, 20, sequential=True))
            jobs.extend(tgt_dp(f"E-p1-v{views}-n{steps}", 1, views, steps, 5)
                        for views, steps in ((8, 250), (4, 500), (2, 1000)))
            jobs.extend(tgt_dp(f"E-p1-v{views}-n{steps}", 1, views, steps, 5)
                        for views, steps in TGT_A_VIEW_BASELINES[seq])
            # Same definition as the P0 E-p1-v4 and v8 baselines (inline evaluation).
            baseline = tgt_dp("E-p1-v2", 1, 2, 62, 20, evaluation=None)
            # Inline evaluation costs about 0.3 s per frame on top of training.
            baseline["est_s"] += 6
            jobs.append(baseline)
            jobs.extend(tgt_dp(f"E-p1-v{views}-n{steps}", 1, views, steps, 20)
                        for steps, views in product(TGT_B_STEPS[seq][1], (8, 4)))
            # The first sequential job compiles cold; L-head already compiled one-card dp.
            jobs[0]["est_s"] += TGT_COLD_S
        else:
            release = 2000 // gpus
            dp_frames, handoff_frames = {4: (12, 16), 8: (16, 28)}[gpus]
            a_repeats, w_repeats, b_repeats = TGT_REPEATS[gpus]
            jobs = []
            for repeat in range(1, max(TGT_REPEATS[gpus]) + 1):
                if repeat <= a_repeats:
                    jobs.append(tgt_dp(f"TA-p{gpus}-n{release}-r{repeat}", gpus, 1, release,
                                       dp_frames))
                if repeat <= w_repeats:
                    jobs.append(tgt_handoff(f"TA-w{gpus}-L{release}-r{repeat}", gpus, 2000,
                                            release, handoff_frames))
                if repeat <= b_repeats:
                    jobs.extend(tgt_dp(f"TB-p{gpus}-n{steps}-r{repeat}", gpus, 1, steps, 20)
                                for steps in TGT_B_STEPS[seq][gpus])
            if gpus == 8:
                jobs.append(tgt_handoff("CT-w8-L62-long", 8, 500, 62, 48))
                # Hardware-quality run: 50 frames, per-frame NPZ saved, no evaluation.
                jobs.append(tgt_dp("Q-p8-n250", 8, 1, 250, 50, evaluation="none"))
                if seq == "juggle":
                    jobs.append(tgt_dp("Q-p8-n31", 8, 1, 31, 50, evaluation="none"))
            if gpus == 4:
                # Frame-split short budget: 248 steps per frame, hand off at step 62.
                jobs.extend(tgt_handoff(f"TB-w4-N248-L62-r{repeat}", 4, 248, 62, 28)
                            for repeat in (1, 2))
                jobs.append(tgt_dp("Q-p4-n500", 4, 1, 500, 50, evaluation="none"))
                if seq == "juggle":
                    jobs.append(tgt_dp("Q-p4-n31", 4, 1, 31, 50, evaluation="none"))
                jobs.append(tgt_handoff("Q-w4-N248-L62", 4, 248, 62, 50, evaluation="none"))
                if seq == "basketball":
                    jobs.extend(tgt_handoff(f"TB-w4-N372-L93-r{repeat}", 4, 372, 93, 28)
                                for repeat in (1, 2))
                    jobs.append(tgt_handoff("Q-w4-N372-L93", 4, 372, 93, 50, evaluation="none"))
            # GPU-to-GPU handoff (--transport d2d), same parameters as the queue jobs.
            if gpus == 8:
                jobs.append(tgt_handoff("D-w8-L62-long", 8, 500, 62, 48, transport="d2d"))
            if gpus == 4:
                jobs.extend(tgt_handoff(f"D-w4-N248-L62-r{repeat}", 4, 248, 62, 28,
                                        transport="d2d") for repeat in (1, 2))
            # The warm-up compiles dp only; the first handoff job compiles cold.
            next(entry for entry in jobs
                 if entry["cmd"][1] == "mgpu/bench/handoff_skip.py")["est_s"] += TGT_COLD_S
        return [load("L-head"), *jobs, load("L-tail")]

    if name == "tgt":
        return tgt_jobs()
    if name in P0_PLANS:
        return p0_jobs()
    if name == "calib":
        job_id = "calib-p1" if seq == SEQ else f"calib-p1-{seq}"
        return [dp(job_id, 1, 13, 62, compiled=True)]
    if name == "smoke":
        count = min(2, gpus)
        jobs = [
            dp("smoke-dp-profile", count, 4, 20, compiled=True, profile=True),
            handoff("smoke-handoff", count, 6, 60, 30, "inline"),
            dp("smoke-dp-single", 1, 3, 20),
        ]
        return jobs
    if name == "h100":
        jobs = [
            dp("h100-dp-p1", 1, 13, 62, profile=True),
            dp("h100-dp-p2-eager", 2, 13, 62, profile=True),
            dp("h100-dp-p2-compile", 2, 13, 62, compiled=True, profile=True),
            handoff("h100-seq-n500", 1, 8, 500, 500, "none", sequential=True, compiled=True),
            handoff("h100-handoff-w2", 2, 8, 500, 250, "none", compiled=True),
        ]
    elif name == "repeat":
        jobs = [
            dp(f"B-p{count}-s{seed}", count, 50, 62, compiled=True, seed=seed)
            for count, seed in product(GPU_COUNTS, (2, 3))
        ]
        for count in (4, 8):
            release = 500 // count
            jobs.append(handoff(f"C-w{count}-L{release}-s2", count, 50, 500, release, "none",
                                compiled=True, seed=2))
    else:
        jobs = [dp("D-p1-n62", 1, 50, 62, compiled=True)]
        if name == "full":
            jobs.append(dp("D-p1-n500", 1, 20, 500, compiled=True))
        for views_per_rank in (2, 4, 8):
            jobs.append(dp(f"E-p1-v{views_per_rank}", 1, 20, 62, compiled=True,
                           views_per_rank=views_per_rank))
        sequential = ((500, 20), (250, 20), (125, 50)) if name == "full" else ((250, 20),)
        for steps, frames in sequential:
            jobs.append(handoff(f"C-seq-n{steps}", 1, frames, steps, steps, "none",
                                sequential=True, compiled=True))
        for count in GPU_COUNTS:
            if name == "full" and count > 1:
                for reg, compiled in product(("replicate", "rank0", "shard"), (False, True)):
                    mode = "compile" if compiled else "eager"
                    jobs.append(dp(f"A-p{count}-{reg}-{mode}", count, 13, 62, reg, compiled,
                                   profile=True))
            jobs.append(dp(f"B-p{count}", count, 50, 62, compiled=True))
            if count > 1:
                release = 500 // count
                jobs.append(handoff(f"C-w{count}-L{release}", count, 50, 500, release, "none",
                                    compiled=True))
        if name == "full":
            jobs.append(handoff("C-w4-L125-eager", 4, 50, 500, 125, "none"))
            jobs.append(dp("B-p8-adam-g", 8, 50, 62, compiled=True, adam="g"))
            jobs.append(handoff("C-w8-inline", 8, 50, 500, 62, "inline", compiled=True))
        # Timing-only runs: no evaluation, no saving, so the frame interval is unbiased.
        for count in GPU_COUNTS:
            jobs.append(dp(f"T-p{count}", count, 20, 62, compiled=True, evaluation="skip"))
        if gpus >= 8:
            for prefix, frames, evaluation in (("H", 50, "none"), ("HT", 20, "skip")):
                for groups, batch in ((2, 4), (4, 2)):
                    jobs.append(hybrid(f"{prefix}-f{groups}b{batch}", groups, batch, frames, evaluation))

    return sorted((entry for entry in jobs if entry["gpus"] <= gpus), key=lambda entry: entry["gpus"])
