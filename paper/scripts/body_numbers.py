"""Number macros and verdict switches of the body text, written to tables/body_macros.tex.

Every value is read from saved results or from a figures/*.json written by the other generators;
nothing is typed in. A value whose source is missing becomes "--".
A switch \\nbIf...{text if true}{text if false} takes two handwritten branches and keeps the one
that the values decide; it never holds text of its own.
"""

import json
from pathlib import Path

from make_all import ROOT, PAPER, Inputs, g0_run, mean_metric
import target_text

SCENES = {"basketball": "Bb", "juggle": "Jg"}
GPU_WORDS = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}
# Single-GPU emulation schedules quoted in the body (Sections 3 and 6.5), per video.
SCHEDULES = {"seqn62": "SeqShort", "seqn175": "SeqMid", "seqn500": "SeqLong",
             "wfcN500L62": "Handoff", "b8N62": "Batch"}
ONLY_ON = {"seqn175": ("basketball",)}
METRICS = {"test_psnr_cc": "Test", "train_psnr": "Train"}


def dec(value, digits=2):
    return "--" if value is None else f"{value:.{digits}f}"


def span(values):
    """'low--high' with two decimals, one value when both round alike, '--' when empty."""
    if not values:
        return "--"
    low, high = dec(min(values)), dec(max(values))
    return low if low == high else f"{low}--{high}"


def quality_macros(inputs, g0):
    """Mean held-out (color-corrected) and training PSNR over frames 1--49 of emulated schedules."""
    found = {}
    for scene, prefix in SCENES.items():
        for schedule, name in SCHEDULES.items():
            if scene not in ONLY_ON.get(schedule, SCENES):
                continue
            result = inputs.read(g0_run(g0, scene, schedule))
            for metric, label in METRICS.items():
                found[f"nb{name}{label}{prefix}"] = dec(mean_metric(result, metric))
    return found


def profile_macros(numbers):
    """Share of the regularizer and its backward pass in a profiled single-view step, percent."""
    shares = numbers.get("per_frame_contrast", {}).get("regularizer_share", {})
    return {f"nbRegShare{prefix}": dec(100 * shares[f"dynamic3dgs_{scene}"]["share"], 0)
            if f"dynamic3dgs_{scene}" in shares else "--" for scene, prefix in SCENES.items()}


def camera_step_macros(numbers):
    """Single-camera sequential steps whose training PSNR 62 steps of P views reach."""
    steps = numbers.get("per_frame_contrast", {}).get("camera_steps", {})
    found = {}
    for scene, prefix in SCENES.items():
        rows = steps.get(scene, {})
        found[f"nbEquivSteps{prefix}"] = str(rows["1"]["steps"]) if "1" in rows else "--"
        for gpus in (4, 8):
            row = rows.get(str(gpus))
            found[f"nbEquiv{GPU_WORDS[gpus]}{prefix}"] = (
                dec(row["equivalent_steps"], 0) if row else "--")
    return found


def weak_macros(scaling):
    """Calibrated weak-scaling efficiency on eight GPUs, percent (exploratory sweep)."""
    weak = scaling.get("weak", {})
    return {f"nbWeakEight{prefix}": dec(100 * weak[scene]["8"]["efficiency_calibrated"], 0)
            if "8" in weak.get(scene, {}) else "--" for scene, prefix in SCENES.items()}


def step_time_macros(summary):
    """Raw ms per camera-split step with one view per GPU (Table step-time)."""
    found = {}
    for scene, prefix in SCENES.items():
        jobs = {e["job"]: e for e in summary.get("scenes", {}).get(scene, {}).get("settings", [])}
        for gpus in (1, 4, 8):
            value = jobs.get(f"T-p{gpus}", {}).get("stats", {}).get("raw_ms_per_step")
            found[f"nbStep{GPU_WORDS[gpus]}{prefix}"] = dec(value and value["mean"])
    return found


def reg_macros(summary):
    """Four-GPU basketball step by regularizer placement (cells of Table reg-steps that
    tables/reg_macros.tex does not hold)."""
    jobs = {e["job"]: e for e in summary.get("scenes", {}).get("basketball", {}).get("settings", [])}
    found = {}
    for name, job in (("nbRegEagerShardFour", "A-p4-shard-eager"),
                      ("nbRegCompileReplicateFour", "A-p4-replicate-compile")):
        value = jobs.get(job, {}).get("stats", {}).get("ms_per_step")
        found[name] = dec(value and value["mean"])
    return found


def memory(model):
    """'A100-40GB' -> '40~GB' (the exploratory sweep records the requested card, not its form)."""
    return model.removeprefix("A100-").replace("GB", "~GB")


def sweep_models(summary, prefixes, scenes=SCENES):
    """the A100 memory size behind each GPU count of an exploratory-sweep table, as
    '<counts> GPUs on <size> A100s' clauses; a count whose videos differ names each video."""
    by_count = {}
    for scene in scenes:
        for entry in summary.get("scenes", {}).get(scene, {}).get("settings", []):
            if entry["job"].startswith(prefixes):
                by_count.setdefault(entry["gpus"], {}).setdefault(
                    "/".join(memory(m) for m in sorted(entry["gpu_models"])) or "--", []).append(scene)
    groups = []  # [(counts, text)], consecutive counts with the same single size merged
    for gpus in sorted(by_count):
        found = by_count[gpus]
        if len(found) == 1:
            what = f"{next(iter(found))} A100s"
        else:
            what = target_text.listing([f"{size} ({target_text.listing(sorted(set(v)))})"
                                        for size, v in sorted(found.items())])
        if groups and groups[-1][1] == what and len(found) == 1:
            groups[-1][0].append(gpus)
        else:
            groups.append(([gpus], what))
    return "; ".join(f"{target_text.listing([GPU_WORDS[g].lower() for g in counts])} "
                     f"GPU{'s' if counts != [1] else ''} on {what}" for counts, what in groups) or "--"


def model_macros(summary):
    """Hardware of Table step-time (T-p*) and Table reg-steps (A-p*, basketball)."""
    return {"nbSweepStepModels": sweep_models(summary, ("T-p",)),
            "nbSweepRegModels": sweep_models(summary, ("A-p",), ("basketball",))}


def hardware_values(targets):
    """GPU model of every timed multi-GPU setting of the repeated and target runs
    (nbBatchModels), and the single-GPU baselines on another model (nbBaselineOther, with the
    switch nbIfBaselinesSame). Model names as nvidia-smi gives them, without 'NVIDIA '."""
    def card(name):
        return name.removeprefix("NVIDIA ")
    models = sorted({card(n) for d in targets.values() for s in d.get("settings", [])
                     for n in s["gpu_names"]})
    other = []
    for scene, data in targets.items():
        for target, found in data.get("targets", {}).items():
            one = found.get("baseline")
            if one and {card(n) for n in one["gpu_names"]} - set(models):
                other.append(f"{scene} target {target} "
                             f"(${one['cameras']}\\times{one['steps']}$, on "
                             f"{target_text.listing(sorted(card(n) for n in one['gpu_names']))})")
    return ({"nbBatchModels": target_text.listing(models) if models else "--",
             "nbBaselineOther": target_text.listing(other) if other else "--"},
            {"nbIfBaselinesSame": not other})


def camera_row(targets, scene, target, gpus):
    rows = targets.get(scene, {}).get("targets", {}).get(target, {}).get("rows", {})
    row = rows.get(f"camera{gpus}")
    return row if row and row.get("met") else None


def scaling_values(targets):
    """Four to eight GPUs, camera split, fastest qualifying timed setting of each video and target.

    Steps<T><Four|Eight><video>: its steps per frame. Gain<T><video>: eight-GPU frame throughput
    over four-GPU (the four-GPU interval over the eight-GPU one); Gain<T>: the range over videos.
    Switches: <video>BEightFaster, eight GPUs shorten the target-B interval; BGainsLess, every
    target-B gain is below every target-A gain."""
    numbers, switches, gains = {}, {}, {"A": [], "B": []}
    for target in ("A", "B"):
        for scene, prefix in SCENES.items():
            four, eight = (camera_row(targets, scene, target, g) for g in (4, 8))
            numbers[f"nbSteps{target}Four{prefix}"] = str(four["steps"]) if four else "--"
            numbers[f"nbSteps{target}Eight{prefix}"] = str(eight["steps"]) if eight else "--"
            gain = four["frame_s"]["mean"] / eight["frame_s"]["mean"] if four and eight else None
            numbers[f"nbGain{target}{prefix}"] = dec(gain)
            if gain is not None:
                gains[target].append(gain)
            if target == "B":
                switches[f"nbIf{prefix}BEightFaster"] = gain is not None and gain > 1
        numbers[f"nbGain{target}"] = span(gains[target])
    switches["nbIfBGainsLess"] = bool(gains["A"] and gains["B"]
                                       and max(gains["B"]) < min(gains["A"]))
    return numbers, switches


def direct_switches(targets):
    """Target B, same GPU count: the camera split is ahead (ratio above one) in every sampling
    window of every cell on four GPUs, on eight GPUs, and on both (the cells and windows of
    \\tgtDirectFourRange and \\tgtDirectEightRange)."""
    ranges, _ = target_text.gpu_ranges([d for _, d in target_text.direct_cells(targets)])
    four, eight = (g in ranges and ranges[g][0] > 1 for g in (4, 8))
    return {"nbIfCameraAheadFour": four, "nbIfCameraAheadEight": eight,
            "nbIfCameraAhead": four and eight}


def values(inputs, g0, root=PAPER):
    """(number macros, switches) of the body text, from root/figures and the g0 results."""
    def read_json(name):
        return inputs.read(Path(root) / "figures" / name)

    numbers = read_json("paper_numbers.json")
    summary = read_json("mgpu_summary.json")
    targets = read_json("targets.json")
    scaling, switches = scaling_values(targets)
    hardware, same = hardware_values(targets)
    return ({
        **profile_macros(numbers),
        **quality_macros(inputs, g0),
        **camera_step_macros(numbers),
        **weak_macros(read_json("scaling.json")),
        **step_time_macros(summary),
        **reg_macros(summary),
        **model_macros(summary),
        **hardware,
        **scaling,
    }, {**switches, **same, **direct_switches(targets)})


def write(out, numbers, switches):
    lines = ["% Generated by scripts/body_numbers.py; sources listed in figures/MANIFEST.json."]
    # The % keeps the line end from adding a space to a paragraph still open at the \input.
    lines += [rf"\gdef\{name}{{{value}}}%" for name, value in numbers.items()]
    lines += [rf"\gdef\{name}#1#2{{{'#1' if value else '#2'}}}%" for name, value in switches.items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(out_root, g0):
    """Write tables/body_macros.tex; return its MANIFEST entry."""
    inputs = Inputs()
    write(Path(out_root) / "tables/body_macros.tex", *values(inputs, Path(g0), out_root))
    return {"tables/body_macros.tex": inputs.manifest_entry()}


if __name__ == "__main__":
    print(generate(PAPER, ROOT / "experiments/g0/results"))
