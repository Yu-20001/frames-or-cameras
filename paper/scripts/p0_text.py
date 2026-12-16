"""Numbers and sentences of the text that depend on which runs fill the main table.

Written to tables/p0_macros.tex with \\gdef, so every section that uses them can load the file.
Each comparison word ("leads", "longer") is chosen from the values, never fixed in the .tex.
"""

from statistics import mean

from make_all import decimal


SCENES = ("basketball", "juggle")
EPSILONS = ("0.00", "0.03", "0.05", "0.10")
PREFIX = {"Basketball": "Bb", "Juggle": "Jg"}
SPLIT = {"Camera": "Cam", "Frame": "Frm"}
COUNT = {4: "Four", 8: "Eight"}
WORD = {4: "four", 8: "eight"}
COLUMN = ("Zero", "Three", "Five", "Ten", "Train")
VIEWS = {"sequential": "sequential training", "E-p1-v2": "one GPU with two views per step",
         "E-p1-v4": "one GPU with four views per step",
         "E-p1-v8": "one GPU with eight views per step"}
PRIMARY = 1  # column of epsilon = 0.03
SAME_STEP_PERCENT = 5  # eight- and four-GPU step times closer than this count as the same


def times(value):
    return "--" if value is None else rf"{value:.2f}$\times$"


def listing(parts):
    parts = list(parts)
    if len(parts) < 3:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def mixes(entry):
    return entry["split"].removeprefix("Mix ")


def ratio(entry, column):
    value = entry["ratios_calibrated"][column]
    return value and value["mean"]


def number_macros(by_key):
    macros = {}
    for scene, a in PREFIX.items():
        for split, b in SPLIT.items():
            for gpus, c in COUNT.items():
                entry = by_key.get((scene, split, gpus))
                name = a + b + c
                for index, column in enumerate(COLUMN):
                    macros[name + column] = times(entry and ratio(entry, index))
                interval = entry and entry["interval_calibrated"]
                macros[name + "Interval"] = "--" if not interval else decimal(interval["mean"])
    for split, b in SPLIT.items():
        values = [ratio(e, PRIMARY) for (_, s, p), e in by_key.items() if s == split and p == 8]
        macros[f"Min{b}Eight"] = times(min((v for v in values if v is not None), default=None))
    return macros


def lead_sentence(by_key):
    """Whether the camera split is ahead of the frame split in every cell of the main table."""
    behind, cells = [], 0
    for (scene, split, gpus), camera in by_key.items():
        frame = by_key.get((scene, "Frame", gpus))
        if split != "Camera" or frame is None:
            continue
        for index, column in enumerate((*EPSILONS, "training PSNR")):
            a, b = ratio(camera, index), ratio(frame, index)
            if a is None or b is None:
                continue
            cells += 1
            if a <= b:
                behind.append(f"{scene.lower()} on {WORD[gpus]} GPUs at {column}")
    if not cells:
        return ""
    if not behind:
        return ("The camera split leads the frame split at four and eight GPUs on both videos at "
                "all four tolerances and on training PSNR")
    return (f"The camera split leads the frame split in {cells - len(behind)} of {cells} "
            f"comparisons; the exceptions are {listing(behind)}")


def work_sentence(by_key):
    rows = [e for (_, s, p), e in sorted(by_key.items()) if s == "Camera" and p == 8]
    fixed = [e["scene"].lower() for e in rows if e["fixed_work"][PRIMARY]]
    if rows and len(fixed) == len(rows):
        return ("Both camera ratios are fixed-work: no cheaper single-GPU run comes within the "
                "tolerance.")
    if fixed:
        return f"Only the {listing(fixed)} camera ratio is fixed-work."
    return "Neither camera ratio is fixed-work."


def baseline_sentence(entry):
    if entry is None:
        return ""
    steps = []
    for kind in entry["baselines"]:
        text = VIEWS.get(kind, "no qualifying run")
        if not steps or steps[-1] != text:
            steps.append(text)
    if len(steps) == 1:
        return f"The baseline is {steps[0]} at every tolerance."
    return "As $\\epsilon$ grows, the baseline moves from " + ", then to ".join(
        [f"{steps[0]} to {steps[1]}", *steps[2:]]) + "."


def strong_sentence(by_key):
    parts = []
    for scene in PREFIX:
        four, eight = (by_key.get((scene, "Camera", p)) for p in (4, 8))
        # Rows from different campaigns have different baselines and are not compared.
        if not four or not eight or four.get("repeated") != eight.get("repeated"):
            continue
        values = [f"from {times(ratio(four, i))} to {times(ratio(eight, i))} at "
                  f"{EPSILONS[i]}~dB" for i in (1, 3)]
        parts.append(f"on {scene.lower()} {listing(values)}")
    if not parts:
        return ""
    return ("From four to eight GPUs the camera split goes " + "; ".join(parts) + ".")


def quality_macro(checks):
    if not checks:
        return ""
    metrics = ("test_psnr_cc", "train_psnr")
    average = max(abs(c[m]["mean_difference"]) for c in checks for m in metrics)
    frame = max(c[m]["max_frame_difference"] for c in checks for m in metrics)
    return ("The saved hardware models of the mixed splits, scored offline, differ from emulation "
            f"by at most {average:.3f}~dB in either mean PSNR and {frame:.2f}~dB on any frame "
            "(Table~\\ref{tab:p0-quality}, appendix).")


def work_clause(by_key):
    rows = [e for (_, s, p), e in by_key.items() if s == "Camera" and p == 8]
    if rows and all(e["fixed_work"][PRIMARY] for e in rows):
        return ", there against one GPU running the same view batch"
    return ""


def comparisons(entries):
    """(mixed entry, camera entry of the same video and GPU count) pairs with hardware timing."""
    camera = {(e["scene"], e["gpus"]): e for e in entries if e["split"] == "Camera"}
    return [(e, camera[e["scene"], e["gpus"]]) for e in entries
            if e["split"].startswith("Mix") and camera.get((e["scene"], e["gpus"]), {}).get("repeated")]


def by_video(pairs):
    """(video, its pairs ordered by GPU count) in the order of SCENES."""
    found = []
    for scene in SCENES:
        mine = [(m, c) for m, c in pairs if m["scene"].lower() == scene]
        if mine:
            found.append((scene, sorted(mine, key=lambda pair: pair[0]["gpus"])))
    return found


def against_camera(pairs, shown):
    """Per video and GPU count: the mixed values next to the camera value they are compared with."""
    videos = []
    for scene, mine in by_video(pairs):
        groups = []
        for gpus in sorted({m["gpus"] for m, _ in mine}):
            group = [(m, c) for m, c in mine if m["gpus"] == gpus]
            mixed = listing(f"{shown(m)} (${mixes(m).strip('$')}$)" for m, _ in group)
            groups.append(f"{mixed} against {shown(group[0][1])} on {WORD[gpus]} GPUs")
        videos.append(f"on {scene}, {', and '.join(groups)}")
    return "; ".join(videos)


def interval_change(pairs):
    """Range per video of how much longer or shorter the mixed frame intervals are."""
    videos = []
    for scene, mine in by_video(pairs):
        values = [100 * (m["interval_calibrated"]["mean"] / c["interval_calibrated"]["mean"] - 1)
                  for m, c in mine]
        low, high = (f"{v:.0f}" for v in (min(values), max(values)))
        if min(values) > 0:
            text = f"{low if low == high else low + '--' + high}\\% longer"
        elif max(values) < 0:
            low, high = (f"{-v:.0f}" for v in (max(values), min(values)))
            text = f"{low if low == high else low + '--' + high}\\% shorter"
        else:
            text = f"between {min(values):+.0f}\\% and {max(values):+.0f}\\% different"
        videos.append(f"on {scene} {text}")
    return "; ".join(videos)


def winners(ahead):
    """Every comparison a mixed split wins: video, split, GPUs, criterion and both ratios."""
    order = sorted(ahead, key=lambda cell: (SCENES.index(cell[0]["scene"].lower()),
                                            cell[0]["gpus"], mixes(cell[0]), cell[2]))
    parts = []
    for m, c, i in order:
        where = ("on training PSNR" if COLUMN[i] == "Train"
                 else f"at $\\epsilon={EPSILONS[i]}$~dB")
        parts.append(f"{m['scene'].lower()}, ${mixes(m).strip('$')}$ on {WORD[m['gpus']]} GPUs "
                     f"{where}: {times(ratio(m, i))} against {times(ratio(c, i))}")
    return "; ".join(parts)


def mix_macros(entries):
    pairs = comparisons(entries)
    names = ("MixAbstract", "MixShort", "MixInterval", "MixIntervalList", "MixSpeedup", "MixModel",
             "MixConclusion")
    if not pairs:
        return dict.fromkeys(names, "")
    scenes = listing(sorted({m["scene"].lower() for m, _ in pairs}))
    cells = [(m, c, i) for m, c in pairs for i in range(len(COLUMN))
             if ratio(m, i) is not None and ratio(c, i) is not None]
    ahead = [(m, c, i) for m, c, i in cells if ratio(m, i) > ratio(c, i)]
    if not ahead:
        verdict = "no mixed split beats the camera split at any tolerance or on training PSNR"
        short = "none beats the camera split at matched quality"
        overall = "none is ahead"
    else:
        listed = f"({winners(ahead)})"
        verdict = (f"a mixed split is ahead of the camera split in {len(ahead)} of {len(cells)} "
                   f"matched-quality comparisons {listed}")
        short = (f"a mix is ahead in {len(ahead)} of {len(cells)} matched-quality comparisons "
                 f"{listed}")
        overall = verdict
    speed = against_camera(pairs, lambda e: times(ratio(e, PRIMARY)))
    intervals = against_camera(
        pairs, lambda e: f"{decimal(e['interval_calibrated']['mean'])}~s")
    change = interval_change(pairs)
    models = []
    for scene, mine in by_video(pairs):
        for m, c in mine:
            if mixes(m) != r"$2\times4$":
                continue
            models.append(
                f"on {scene}, $2\\times4$ reaches {times(ratio(m, PRIMARY))} and the camera split "
                f"{times(ratio(c, PRIMARY))}, with frame intervals of "
                f"{decimal(m['interval_calibrated']['mean'])} and "
                f"{decimal(c['interval_calibrated']['mean'])}~s")
    model = f"In hardware timing {'; '.join(models)}." if models else ""
    return {
        "MixAbstract": f"In repeated {scenes} timing, {verdict}.",
        "MixShort": f"In repeated timing on {scenes}, {short}.",
        "MixInterval": ("In the repeated runs, the frame intervals of the mixed splits against "
                        f"those of the camera split are: {intervals}. Relative to the camera split "
                        f"they are: {change}."),
        # The same intervals without the relative change, which tgtMixSentence gives per cell.
        "MixIntervalList": ("In the repeated runs, the frame intervals of the mixed splits "
                            f"against those of the camera split are: {intervals}."),
        "MixSpeedup": (f"At $\\epsilon=0.03$~dB the speedups of the mixed splits against those of "
                       f"the camera split are: {speed}. Over all tolerances and training PSNR, "
                       f"{overall}."),
        "MixModel": model,
        "MixConclusion": (f"Mixing both splits, timed on {scenes}, gave these frame intervals "
                          f"relative to the camera split's: {change}. Overall, {verdict}."),
    }


def campaign_macros(entries, repeated):
    names = ("RepeatedScenes", "Firm", "StepTime", "FixedWork", "Handoff", "HandoffCost",
             "FixedSteps")
    result = dict.fromkeys(names, "")
    rows = repeated.get("rows", [])
    if not rows:
        return result
    scenes = [s for s in SCENES if any(r["scene"] == s for r in rows)]
    result["RepeatedScenes"] = listing(scenes)
    sentences = []
    for scene in scenes:
        mine = [r for r in rows if r["scene"] == scene]
        spreads = [r["frame_s"]["sd"] for r in mine if r["frame_s"]["sd"] is not None]
        warm = [(r["warmup_raw_s"]["mean"], r["raw_s"]["mean"], r["gpus"])
                for r in sorted(mine, key=lambda r: r["gpus"]) if r["warmup_raw_s"]]
        if spreads:
            sentences.append(f"In the repeated {scene} runs the largest sample standard deviation "
                             f"of a calibrated frame interval is {max(spreads):.3f}~s.")
        if warm:
            cold = listing(f"{a:.2f} against {b:.2f}~s on {WORD[p]} GPUs" for a, b, p in warm)
            sentences.append("The excluded first job of a launch, which compiles from a cold "
                             f"cache, took {cold} (raw).")
    others = [s for s in SCENES if s not in scenes]
    if others:
        sentences.append(f"The {listing(others)} rows are single runs of the first sweep.")
    result["Firm"] = " ".join(sentences)

    steps, work, changes = [], [], []
    for scene in scenes:
        found = repeated.get("step_time", {}).get(scene, {})
        if "4" in found and "8" in found:
            a, b = found["4"], found["8"]
            change = 100 * (b["mean"] / a["mean"] - 1)
            changes.append(change)
            steps.append(f"on {scene} a step takes {a['mean']:.1f}~ms on four GPUs and "
                         f"{b['mean']:.1f}~ms on eight ({change:+.1f}\\%; raw, "
                         f"$n={a['n']}$ and {b['n']})")
        values = repeated.get("fixed_work", {}).get(scene, {})
        if values:
            parts = listing(
                f"{times(v['speedup']['mean'])} on {WORD[int(p)]} GPUs "
                f"({100 * v['efficiency']['mean']:.0f}\\% efficiency)"
                for p, v in sorted(values.items(), key=lambda kv: int(kv[0])))
            work.append(f"on {scene} {parts}")
    if steps:
        if all(abs(c) < SAME_STEP_PERCENT for c in changes):
            verdict = ("The rise does not recur: eight GPUs take about as long per step as four, "
                       "so a frame's training time is its step count times a per-step time that "
                       "the added GPUs do not shorten.")
        elif all(c > 0 for c in changes):
            verdict = "The rise recurs there."
        else:
            verdict = "Step time changes differently across videos there."
        result["StepTime"] = ("In the repeated runs on one GPU type, " + "; ".join(steps) + ". "
                              + verdict)
    if work:
        result["FixedWork"] = ("In the repeated runs, with one-GPU times from an A100 of the same "
                               "memory size, it reaches " + "; ".join(work) + ".")

    handoffs, costs, fixed = [], [], []
    for scene in scenes:
        frames = sorted((r for r in rows if r["scene"] == scene and r["split"] == "Frame"),
                        key=lambda r: r["gpus"])
        if frames:
            curve = repeated["baselines"][scene]["time_curve"]
            sequential = next(p["frame_s"] for p in curve if p["steps"] == 500)
            fixed.append(f"on {scene} " + listing(
                f"{times(mean(sequential / x['frame_s'] for x in r['runs']))} on "
                f"{WORD[r['gpus']]} GPUs" for r in frames))
        for row in frames:
            if row["gpus"] != 8 or not row.get("handoff_ms"):
                continue
            costs.append(
                f"In the repeated eight-GPU {scene} frame split a handoff takes "
                f"{row['handoff_ms']['send']:.0f}~ms to send and "
                f"{row['handoff_ms']['recv']:.0f}~ms to receive, which can overlap other frames' "
                f"work, against a mean frame interval of {row['raw_s']['mean']:.2f}~s (raw).")
            handoffs.append(costs[-1])
            if row.get("interval_count") and row.get("median_speedup"):
                handoffs.append(
                    f"That mean rests on {row['interval_count']} intervals between the first and "
                    f"last eight frames of a 20-frame run; the median per-worker interval, "
                    f"{row['median_raw_s']:.2f}~s, would give {times(row['median_speedup'])} "
                    "instead of "
                    f"{times(row['test']['0.03']['calibrated']['mean'])} at $\\epsilon=0.03$~dB.")
    result["Handoff"] = " ".join(handoffs)
    result["HandoffCost"] = " ".join(costs)
    if fixed:
        result["FixedSteps"] = ("The repeated runs, which save no models, reach "
                                + "; ".join(fixed) + " (calibrated).")
    return result


def profile_macro(profiles):
    parts = []
    for scene in SCENES:
        mine = {r["prefetch"]: r for r in profiles if r["scene"] == scene}
        if not mine:
            continue
        row = mine.get(True) or mine[False]
        gpus = WORD.get(row["gpus"], str(row["gpus"]))
        compute = [r["compute_ms"] for r in row["ranks"]]
        waits = [r["wait_ms"] for r in row["ranks"]]
        transfer = row["ranks"][0]["transfer_ms"]
        how = "with" if row["prefetch"] else "without"
        text = (f"A profile of the {gpus}-GPU {scene} step that synchronizes after every segment "
                f"(Table~\\ref{{tab:p0-profile}}, appendix) gives, {how} prefetching, "
                f"{min(compute):.1f}--{max(compute):.1f}~ms of computation per rank, about "
                f"{transfer:.1f}~ms of collective transfer, and up to {max(waits):.1f}~ms of "
                f"waiting for slower ranks, in a step of {row['ms_per_step']:.1f}~ms; computation "
                f"is {100 * mean(compute) / row['ms_per_step']:.0f}\\% of the step on average.")
        if True in mine and False in mine:
            text += (f" Without prefetching the step takes {mine[False]['ms_per_step']:.1f}~ms.")
        parts.append(text)
    return " ".join(parts)


def profile_numbers(profiles, scene="basketball"):
    """the numbers of ProfileSentence for the text, one scene (the run with prefetching):
    computation per rank (range, ms), collective transfer (ms), largest wait (ms), step (ms) and the
    mean computation share of the step (%); '--' without a profile."""
    mine = {r["prefetch"]: r for r in profiles if r["scene"] == scene}
    names = ("ProfileCompute", "ProfileTransfer", "ProfileWait", "ProfileStep", "ProfileShare",
             "ProfileGpus")
    if not mine:
        return {name: "--" for name in names}
    row = mine.get(True) or mine[False]
    compute = [r["compute_ms"] for r in row["ranks"]]
    low, high = f"{min(compute):.1f}", f"{max(compute):.1f}"
    return dict(zip(names, (
        low if low == high else f"{low}--{high}", f"{row['ranks'][0]['transfer_ms']:.1f}",
        f"{max(r['wait_ms'] for r in row['ranks']):.1f}", f"{row['ms_per_step']:.1f}",
        f"{100 * mean(compute) / row['ms_per_step']:.0f}", WORD.get(row["gpus"], str(row["gpus"])))))


def macros(entries, repeated, profiles):
    by_key = {(e["scene"], e["split"], e["gpus"]): e for e in entries}
    juggle = by_key.get(("Juggle", "Camera", 8))
    return {
        **number_macros(by_key),
        "LeadSentence": lead_sentence(by_key),
        "WorkSentence": work_sentence(by_key),
        "WorkClause": work_clause(by_key),
        "QualityCheck": quality_macro(repeated.get("hardware_check", [])),
        "JgBaselineSentence": baseline_sentence(juggle),
        "StrongSentence": strong_sentence(by_key),
        **mix_macros(entries),
        **campaign_macros(entries, repeated),
        "ProfileSentence": profile_macro(profiles),
        **profile_numbers(profiles),
    }


# Sentences that counted wins over the per-row tolerance baselines. The text now compares at fixed
# targets (scripts/targets.py), so they are no longer written.
RETIRED = ("MixAbstract", "MixShort", "MixSpeedup", "MixConclusion")


def write(out, entries, repeated, profiles):
    lines = ["% Generated by scripts/p0_text.py; sources in figures/tab_main_rows.json."]
    # The % keeps the line end from adding a space to a paragraph still open at the \input.
    lines += [rf"\gdef\meas{name}{{{value}}}%"
              for name, value in macros(entries, repeated, profiles).items()
              if name not in RETIRED]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
