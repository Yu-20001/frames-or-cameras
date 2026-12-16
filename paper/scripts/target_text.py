"""Sentences and numbers of the text that depend on the fixed-target comparison.

Written to tables/tgt_macros.tex with \\gdef. Every verdict ("no faster", "shorter", "depends")
is chosen from the values. A sentence about speedups holds no digit while its single-GPU baseline
is missing.
"""

import re

from make_all import decimal
import p0_text
import targets


PREFIX = {"basketball": "Bb", "juggle": "Jg"}
ROW_NAMES = {"one": "One", "camera4": "CamFour", "camera8": "CamEight", "frame4": "FrmFour",
             "frame8": "FrmEight", "mixed4": "MixFour", "mixed8": "MixEight"}
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve")
SPLITS = (("camera", ("camera4", "camera8")), ("frame", ("frame4", "frame8")),
          ("mixed", ("mixed4", "mixed8")))
PURE_SPLITS = SPLITS[:2]
TIMES = r"$\times$"
JUMP_QUALITY_DB = 0.01


def word(count):
    return WORDS[count] if count < len(WORDS) else str(count)


def listing(parts):
    return p0_text.listing(parts)


def times(value):
    return "--" if value is None else rf"{value['mean']:.2f}{TIMES}"


def seconds(value):
    return rf"{value:.2f}~s"


def config(setting):
    """Cameras x steps, N/L (with " (GPU)" for a GPU-to-GPU handoff), or F x B with N/L."""
    if setting is None:
        return "--"
    split = setting.get("split")  # a single-GPU baseline has none
    if split == "frame":
        # A GPU-to-GPU handoff is named; the default (through host memory) is not.
        gpu = " (GPU)" if setting.get("transport") == "d2d" else ""
        return f"{setting['steps']}/{setting['release']}{gpu}"
    if split == "mixed":
        return (rf"{setting['groups']}{TIMES}{setting['cameras']}, "
                f"{setting['steps']}/{setting['release']}")
    return rf"{setting['cameras']}{TIMES}{setting['steps']}"


def described(baseline):
    """The single-GPU run used as a baseline, in words."""
    if baseline is None:
        return "no timed single-GPU run reaches the target without extrapolation"
    if baseline["kind"] == "views":
        return (f"one GPU with {baseline['cameras']} views per step for {baseline['steps']} "
                f"steps, timed, {seconds(baseline['frame_s'])}")
    timed = baseline["timed_steps"]
    flags = baseline["interpolated"]
    if not (flags["quality"] or flags["time"]):
        how = "emulated quality, timed"
    else:
        quality = "quality interpolated in log steps" if flags["quality"] else "emulated quality"
        time = (f"time interpolated between the timed {timed[0]} and {timed[1]} steps"
                if flags["time"] else "timed")
        how = f"{quality} and {time}"
    return (f"one GPU with {baseline['steps']} sequential steps, {how}, "
            f"{seconds(baseline['frame_s'])}")


def met(row):
    return bool(row and row["met"])


def quality_ends(data, baseline):
    """The two emulated step budgets a sequential baseline's quality is interpolated between."""
    return [b for b in targets.bracket([p["steps"] for p in data["sequential_curve"]],
                                       baseline["steps"]) if b is not None]


def number_macros(scenes):
    macros = {}
    for scene, prefix in PREFIX.items():
        for target in targets.TARGETS:
            data = scenes.get(scene, {}).get("targets", {}).get(target, {})
            baseline = data.get("baseline")
            for key, name in ROW_NAMES.items():
                row = baseline if key == "one" else data.get("rows", {}).get(key)
                full = prefix + target + name
                if row is None:
                    for suffix in ("Config", "Interval", "Speed", "Orig", "TestMargin",
                                   "TrainMargin"):
                        macros[full + suffix] = "--"
                    continue
                interval = row["frame_s"] if key == "one" else row["frame_s"]["mean"]
                macros[full + "Config"] = config(row)
                macros[full + "Interval"] = decimal(interval)
                macros[full + "Speed"] = ("--" if key == "one" else times(row.get("speedup")))
                macros[full + "Orig"] = ("--" if key == "one"
                                         else times(row.get("speedup_original")))
                for metric, label in (("test_psnr_cc", "Test"), ("train_psnr", "Train")):
                    macros[full + label + "Margin"] = f"{row['margins'][metric]:+.3f}"
    return macros


def reference_sentence(scenes):
    parts = [f"{d['reference']['test_psnr_cc']:.2f} and {d['reference']['train_psnr']:.2f}~dB "
             f"on {scene}" for scene, d in scenes.items()]
    return f"$Q_{{\\mathrm{{test}}}}$ and $Q_{{\\mathrm{{train}}}}$ are {listing(parts)}." if parts else ""


def short_of_target(data, target, split):
    """Why no timed setting of a split qualifies, from the closest one of each metric."""
    found = [s for s in data["settings"] if s["main"] and s["split"] == split]
    if not found:
        return "none timed"
    short = []
    for metric, label in (("train_psnr", "training PSNR"), ("test_psnr_cc", "held-out PSNR")):
        if metric not in targets.TARGETS[target]:
            continue
        values = [targets.margins(s["quality"], data["reference"])[metric] for s in found]
        if max(values) < 0:
            short.append(f"{label} at least {-max(values):.2f}~dB short")
    return "no timed setting qualifies" + (f" ({listing(short)})" if short else "")


def split_clause(data, target, split, keys):
    rows = data["targets"][target]["rows"]
    if not any(met(rows[k]) for k in keys):
        return f"{split} split, {short_of_target(data, target, split)}"
    parts = []
    for key in keys:
        gpus = WORDS[int(key[-1])]
        row = rows[key]
        if met(row):
            how = f" (${row['groups']}\\times{row['cameras']}$)" if split == "mixed" else ""
            parts.append(f"{seconds(row['frame_s']['mean'])} on {gpus} GPUs{how}")
        elif row is None:
            parts.append(f"not timed on {gpus}")
        else:
            parts.append(f"no qualifying setting on {gpus}")
    return f"{split} split, {listing(parts)}"


def speed_clause(rows, key):
    """Speedups of the qualifying rows in the order they were listed."""
    parts = []
    for split, keys in SPLITS:
        found = [times(rows[k][key]) for k in keys if met(rows[k]) and rows[k][key]]
        if found:
            parts.append(f"{listing(found)} for the {split} split")
    return listing(parts)


def same_work(row, baseline):
    """A camera row whose single-GPU baseline runs the same views per step and steps."""
    return bool(met(row) and baseline and baseline["kind"] == "views"
                and row["split"] == "camera"
                and (baseline["cameras"], baseline["steps"]) == (row["cameras"], row["steps"]))


def same_work_clause(row, baseline):
    return (f"one GPU and {word(row['gpus'])} GPUs both train {baseline['cameras']} views per "
            f"step for {baseline['steps']} steps per frame")


def timed_scope(four, eight, split):
    """Which timed settings a four-against-eight verdict holds for."""
    if split == "camera" and four["steps"] == eight["steps"]:
        return f"in the timed {four['steps']}-step settings"
    same = (f", both with a {four['release']}-step release"
            if four.get("release") is not None and four.get("release") == eight.get("release")
            else "")
    return f"for the timed settings {config(four)} and {config(eight)}{same}"


def eight_against_four(rows, split):
    four, eight = rows[f"{split}4"], rows[f"{split}8"]
    if not (met(four) and met(eight)):
        return ""
    change = 100 * (eight["frame_s"]["mean"] / four["frame_s"]["mean"] - 1)
    where = timed_scope(four, eight, split)
    if change >= 0:
        return (f"With the {split} split, eight GPUs are no faster than four {where} "
                f"({change:+.0f}\\% in time).")
    return f"Eight GPUs shorten the {split}-split interval by {-change:.0f}\\% against four."


def count_values(rows, key):
    return sum(1 for r in rows.values() if met(r) and r[key])


def video_result(scene, data, target):
    rows = data["targets"][target]["rows"]
    baseline = data["targets"][target]["baseline"]
    clauses = [split_clause(data, target, split, keys) for split, keys in SPLITS]
    text = [f"On {scene}, the frame intervals at target {target} are: {'; '.join(clauses)}."]
    for split, _ in PURE_SPLITS:
        verdict = eight_against_four(rows, split)
        if verdict:
            text.append(verdict)
    qualifying = [r for r in rows.values() if met(r)]
    if baseline is not None:
        # Speedup = single-GPU time of the baseline divided by the parallel frame interval.
        many = count_values(rows, "speedup") > 1
        text.append(f"The baseline is {described(baseline)}" + (
            "; its time divided by the interval gives "
            + ("speedups of " if many else "a speedup of ") + f"{speed_clause(rows, 'speedup')}."
            if qualifying else "."))
        for row in rows.values():
            if same_work(row, baseline):
                text.append(f"The {word(row['gpus'])}-GPU camera-split ratio is a measured "
                            f"same-work time ratio ({same_work_clause(row, baseline)}); that the "
                            "single-GPU run meets the target rests on emulation.")
    original = [r for r in rows.values() if met(r) and r["speedup_original"]]
    if 0 < len(original) <= 2:  # a longer list is in the table
        many = len(original) > 1
        text.append("Against the timed original schedule the "
                    + ("ratios are " if many else "ratio is ")
                    + f"{speed_clause(rows, 'speedup_original')}, which also includes the change "
                    "of schedule.")
    return " ".join(text)


def result_sentence(scenes, target):
    text = [video_result(scene, data, target) for scene, data in scenes.items()]
    missing = [s for s, d in scenes.items() if d["targets"][target]["baseline"] is None]
    if missing:
        text.append(f"No speedup over one GPU is reported on {listing(missing)} at target "
                    f"{target}: {described(None)}.")
    return " ".join(text)


def original_sentence(scenes):
    timed, absent = [], []
    for scene, data in scenes.items():
        if data["original"] is None:
            absent.append(scene)
        else:
            timed.append(f"{seconds(data['original']['frame_s']['mean'])} on {scene}")
    text = []
    if timed:
        text.append(f"One GPU takes {listing(timed)} per frame for the original schedule.")
    if absent:
        text.append("The original schedule has not been timed on this GPU type for "
                    f"{listing(absent)}, so no ratio against it is given there.")
    return " ".join(text)


def campaign_sentence(scenes):
    """How much the target campaign has timed so far; the appendix tables list the runs."""
    parts = []
    for scene, data in scenes.items():
        counts = (("multi-GPU", sum(s["campaign"] == "tgt" for s in data["settings"])),
                  ("single-GPU", sum(t["campaign"] == "tgt" for t in
                                     (*data["sequential_times"], *data["view_batches"]))))
        found = [f"{word(n)} {kind} setting{'s' * (n > 1)}" for kind, n in counts if n]
        if found:
            parts.append(f"{listing(found)} on {scene}")
    if not parts:
        return "No target run is available."
    return ("The target runs so far cover " + "; ".join(parts)
            + " (Appendix~\\ref{sec:app-targets}).")


def held_out_abstract(scenes):
    """Target B against the fastest qualifying single-GPU schedule (interpolated where marked)."""
    found, flat, faster = [], [], []
    for scene, data in scenes.items():
        rows = data["targets"]["B"]["rows"]
        four, eight = rows["camera4"], rows["camera8"]
        if met(four) and four["speedup"]:
            found.append((scene, times(four["speedup"])))
        if met(four) and met(eight):
            where = timed_scope(four, eight, "camera")
            (flat if eight["frame_s"]["mean"] >= four["frame_s"]["mean"] else faster).append(
                (scene, where))
    if not found:
        return ("Holding only held-out PSNR, no speedup of a four-GPU camera split over one GPU "
                "is reported yet.")
    first, *rest = found
    gains = listing([f"{first[1]} the frame throughput of the fastest qualifying single-GPU run "
                     f"on {first[0]}", *(f"{value} on {scene}" for scene, value in rest)])
    text = f"Holding only held-out PSNR, a four-GPU camera split reaches {gains}"
    for verdict, found_scenes in (("no faster than four", flat), ("faster than four", faster)):
        for where in sorted({w for _, w in found_scenes}):
            names = [s for s, w in found_scenes if w == where]
            text += f"; eight GPUs are {verdict} on {listing(names)} {where}"
    return text + "."


def row_label(key):
    split, gpus = key[:-1], WORDS[int(key[-1])]
    return f"the {gpus}-GPU {split} split"


QUALITY_PHRASE = {"hardware": "a hardware run", "multi-process": "a multi-process run",
                  "emulated": "emulation"}


def work_quality(rows):
    """Where the quality behind an equal-work ratio comes from: the single-GPU run is always
    emulated; the multi-GPU row says its own source."""
    sources = sorted({r["quality"]["source"] for r in rows})
    if sources == ["emulated"]:
        return "quality emulated"
    gpus = sorted({word(r["gpus"]) for r in rows})
    return (f"one-GPU quality emulated, {listing(gpus)}-GPU quality from "
            f"{listing([QUALITY_PHRASE[x] for x in sources])}")


def gain_phrase(scene, row, baseline):
    value = times(row["speedup"])
    if same_work(row, baseline):
        return (f"{value} on {scene} over one GPU doing the same work ({word(baseline['cameras'])} "
                f"views, {baseline['steps']} steps per frame; {work_quality([row])})")
    return f"{value} on {scene} over the fastest qualifying single-GPU schedule"


def best_of(data):
    """The qualifying row of target A with the highest speedup."""
    rows = data["targets"]["A"]["rows"]
    return max((r for r in rows.values() if met(r) and r["speedup"]),
               key=lambda r: r["speedup"]["mean"])


def both_abstract(scenes):
    """What changes when training PSNR must be held too."""
    gains, qualifiers = [], []
    for scene, data in scenes.items():
        rows = data["targets"]["A"]["rows"]
        baseline = data["targets"]["A"]["baseline"]
        speeds = [(r, r["speedup"]) for r in rows.values() if met(r) and r["speedup"]]
        if speeds:
            best = max(speeds, key=lambda pair: pair[1]["mean"])[0]
            gains.append((scene, gain_phrase(scene, best, baseline)))
        found = [row_label(k) for k, r in rows.items() if met(r)]
        if not found:
            qualifiers.append(f"no timed setting qualifies on {scene}")
        elif len(found) == 1:
            qualifiers.append(f"only {found[0]} qualifies on {scene}")
        else:
            qualifiers.append(f"{listing(found)} qualify on {scene}")
    if gains:
        same = [d["targets"]["A"]["baseline"] for d in scenes.values()]
        if (len(gains) > 1 and len(gains) == len(scenes) and all(b and b["kind"] == "views" for b in same)
                and len({(b["cameras"], b["steps"]) for b in same}) == 1
                and all(same_work(best_of(d), d["targets"]["A"]["baseline"])
                        for d in scenes.values())):
            baseline = same[0]
            values = [f"{times(best_of(d)['speedup'])} on {scene}" for scene, d in scenes.items()]
            parts = (f"{listing(values)} over one GPU doing the same work ({word(baseline['cameras'])} "
                     f"views per step; {work_quality([best_of(d) for d in scenes.values()])})")
        else:
            parts = listing([phrase for _, phrase in gains])
        text = f"Holding training PSNR as well, the best qualifying split gains {parts}"
        missing = [s for s in scenes if s not in dict(gains)]
        if missing:
            text += f", with no ratio yet on {listing(missing)}"
        return text + "."
    pending = any(d["targets"]["A"]["baseline"] is None for d in scenes.values())
    text = f"Holding training PSNR as well, among the timed settings {listing(qualifiers)}"
    if pending:
        text += "; speedups over one GPU await longer single-GPU timings"
    return text + "."


def direct_cells(scenes, target="B"):
    """(video, comparison) of every GPU count at which both pure splits qualify."""
    return [(scene, d) for scene, data in scenes.items()
            for d in data.get("direct", {}).get(target, [])]


def direct_ratio(cell):
    return f"{cell['ratio']:.2f}"


def raw_ratios(cells):
    return [f"{c['raw_ratio']:.2f}{TIMES}" for c in cells]


def direct_macros(scenes):
    """The ratio of each same-GPU-count cell, and the sentences that cite them."""
    macros = {}
    found = {(scene, d["gpus"]): d for scene, d in direct_cells(scenes)}
    for scene, prefix in PREFIX.items():
        for gpus in (4, 8):
            cell = found.get((scene, gpus))
            macros[f"Direct{prefix}{WORDS[gpus].capitalize()}"] = (
                "--" if cell is None else direct_ratio(cell) + TIMES)
    cells = [d for _, d in found.items()]
    if not cells:
        macros["DirectRange"] = ""
        macros["DirectWindows"] = ""
        macros["DirectByGpus"] = ""
        macros["AbstractDirect"] = ("Holding only held-out PSNR, no GPU count yet has both splits "
                                    "qualifying.")
        macros["DirectSentence"] = ""
        macros["DirectWindowSentence"] = ""
        return macros
    low, high = (f"{f(c['ratio'] for c in cells):.2f}" for f in (min, max))
    value = low if low == high else f"{low}--{high}"
    macros["DirectRange"] = value + TIMES
    by_gpus = ratios_by_gpus(cells, scenes)
    macros["DirectByGpus"] = by_gpus
    macros["AbstractDirect"] = (
        f"Holding only held-out PSNR, in the {word(len(cells))} case{'s' * (len(cells) > 1)} "
        f"where both splits qualify on the same number of GPUs, {by_gpus}.")
    agree = all(f"{c['ratio']:.2f}" == f"{c['raw_ratio']:.2f}" for c in cells)
    consistent = all(c["same_order"] for c in cells)
    check = (" Both splits of a case share one calibration factor, which cancels, so raw "
             "intervals give the same ratio and do not test the choice of window." if agree
             else (" The two splits of a cell can have different calibration factors; raw "
                   f"intervals give {listing(raw_ratios(cells))} and "
                   "the same order.") if consistent
             else " Raw and calibrated intervals disagree in order in at least one case.")
    macros["DirectWindows"] = other_windows(cells)
    macros["DirectSentence"] = (
        "Each ratio divides unrounded mean calibrated intervals and needs no single-GPU "
        "baseline." + check)
    macros["DirectWindowSentence"] = window_sentence(found)
    return macros


def gpu_ranges(cells):
    """({GPU count: (lowest, highest) ratio}, whether every cell has all three windows).

    Every window of a cell counts when the cells have all three; otherwise the central window alone.
    """
    complete = all(c.get("windows") and {"all", "median"} <= set(c["windows"]["ratio"])
                   for c in cells)
    spans = {}
    for c in cells:
        values = ([c["ratio"], *(c["windows"]["ratio"][k] for k in ("all", "median"))]
                  if complete else [c["ratio"]])
        spans.setdefault(c["gpus"], []).extend(values)
    return {g: (min(v), max(v)) for g, v in sorted(spans.items())}, complete


def direct_range_on(scenes, gpus):
    """The same-GPU-count ratio range on `gpus` GPUs over the windows of DirectByGpus, 'low--high',
    no unit (the text adds it); empty when no cell has that many GPUs."""
    ranges, _ = gpu_ranges([d for _, d in direct_cells(scenes)])
    return span_range(list(ranges[gpus])) if gpus in ranges else ""


def ratios_by_gpus(cells, scenes):
    """Frame-over-camera ratio range per GPU count over the sampling windows, in one phrase.

    Every window of a cell counts when the cell has all three; otherwise the central window alone.
    Names the host-side stalls of the long frame-split runs when a run of these cells has one; runs
    that no cell uses (a host-memory setting that lost its row to a GPU-to-GPU one) are not named.
    """
    ranges, complete = gpu_ranges(cells)
    ahead = all(lo > 1 for lo, _ in ranges.values())

    def span_text(g):
        lo, hi = (f"{x:.2f}" for x in ranges[g])
        return (lo if lo == hi else f"{lo}--{hi}") + TIMES

    gpus = list(ranges)
    first, rest = gpus[0], gpus[1:]
    if ahead:
        text = (f"the camera split sustains {span_text(first)} the frame throughput of the frame "
                f"split on {word(first)} GPUs"
                + "".join(f" and {span_text(g)} on {word(g)}" for g in rest))
    else:
        text = (f"the frame split's interval is {span_text(first)} the camera split's on "
                f"{word(first)} GPUs" + "".join(f" and {span_text(g)} on {word(g)}" for g in rest))
    text += ", across three steady-state windows" if complete else ", in the central window"
    used = {r["path"] for c in cells for r in (c.get("windows") or {}).get("runs", [])}
    clause = stall_clause(scenes)
    if clause and any(run["path"] in used for _, _, run in stalled_runs(scenes)):
        text += f"; {clause}"
    return text


WINDOWS = (("central", "central window"), ("all", "all-gap window"), ("median", "median gap"))


def other_windows(cells):
    """What names the central window and how the other windows order the splits (no parentheses)."""
    other = [c["windows"]["ratio"][k] for c in cells if c.get("windows")
             for k in ("all", "median") if k in c["windows"]["ratio"]]
    if not other or len(other) != 2 * len(cells):
        return "central window"
    if all(r > 1 for r in other) and all(c["ratio"] > 1 for c in cells):
        smaller = all(c["windows"]["ratio"][k] <= c["ratio"] for c in cells
                      for k in ("all", "median"))
        return ("central window; the all-gap and median windows agree in order, "
                + ("with smaller ratios" if smaller else "with other ratios"))
    return "central window; the other windows do not all agree"


def window_sentence(found):
    """The same ratios under every sampling window, ordering and spread stated as they are."""
    cells = [(scene, d) for (scene, _), d in found.items() if d.get("windows")]
    if not cells or len(cells) != len(found):
        return ""
    ratios = [{name: d["windows"]["ratio"].get(name) for name, _ in WINDOWS} for _, d in cells]
    if any(value is None for row in ratios for value in row.values()):
        return ""
    central = [d["windows"]["central_n"] for _, d in cells]
    whole = [d["windows"]["all_n"] for _, d in cells]
    low, high = min(n for ns in central for n in ns), max(n for ns in central for n in ns)
    full = sorted({n for ns in whole for n in ns})
    counts = (f"{low}--{high}" if low != high else f"{low}")
    total = f"{full[0]}" if len(full) == 1 else f"{full[0]}--{full[-1]}"
    every = listing(f"{row['all']:.2f}{TIMES}" for row in ratios)
    median = listing(f"{row['median']:.2f}{TIMES}" for row in ratios)
    flat = [(value, scene, d["gpus"], name) for (scene, d), row in zip(cells, ratios)
            for name, value in row.items()]
    ahead = all(value > 1 for value, *_ in flat)
    closest = min(flat)
    window = dict(WINDOWS)[closest[3]]
    spread = []
    for gpus in sorted({d["gpus"] for _, d in cells}):
        values = [value for value, _, g, _ in flat if g == gpus]
        spread.append(f"{min(values):.2f}--{max(values):.2f}{TIMES} on {word(gpus)} GPUs")
    if ahead:
        order = (f"The camera split leads under all three windows, by {listing(spread)}; the ratio "
                 f"is closest to one, {closest[0]:.2f}{TIMES}, for {closest[1]} on "
                 f"{word(closest[2])} GPUs ({window})")
    else:
        # One clause per case, listing the windows in which the frame split is not slower.
        worse = {}
        for value, scene, g, name in flat:
            if value <= 1:
                worse.setdefault((scene, g), []).append(f"{dict(WINDOWS)[name]}, {value:.2f}{TIMES}")
        cases = [f"{scene} on {word(g)} GPUs ({'; '.join(parts)})"
                 for (scene, g), parts in worse.items()]
        order = ("The order is not the same under every window: the frame split is not slower "
                 f"for {listing(cases)}")
    return (f"Taking every adjacent gap of each frame-split run instead ({counts} gaps in the central "
            f"window, {total} in all) gives {every}; the median gap of each run, for both splits, "
            f"gives {median}. {order}. No window verifies a long-sequence asymptote.")


def interval_variant_sentence(scenes):
    """Sensitivity of the target-A headline ratio (eight-GPU camera split over the one-GPU
    view-batch baseline) to the definition of the single-GPU time."""
    for scene, data in scenes.items():
        found = data["targets"]["A"]
        variant = found.get("baseline_interval_variant")
        row = found["rows"].get("camera8")
        if not (variant and met(row) and row["speedup"] and variant["speedups"].get("camera8")):
            continue
        return (f"A single-GPU view-batch time is the mean training time of the "
                f"{variant['train_frames']} frames after the first, without loading. Using instead "
                f"that run's mean gap between adjacent completions, as camera runs report, and "
                f"keeping the calibration factor, moves {scene} target A from "
                f"{row['speedup']['mean']:.2f}{TIMES} to "
                f"{variant['speedups']['camera8']['mean']:.2f}{TIMES}.")
    return ""


def frame_budget_sentence(scenes):
    """Which frame-split budgets were timed, and the four-GPU setting of equal load."""
    timed = {}
    for data in scenes.values():
        for s in data["settings"]:
            if s["split"] == "frame":
                timed.setdefault(s["gpus"], set()).add((s["steps"], s["release"]))
    if 4 not in timed or 8 not in timed or len(timed[8]) != 1:
        return ""
    (n8, l8), = timed[8]
    equal = (n8 // 8 * 4, l8)
    if equal not in timed[4]:
        return ""
    # the equal-load setting first, then the others by N (four settings with 372/93).
    four = sorted(timed[4], key=lambda nl: (nl != equal, nl))
    names = listing([f"{n}/{l}" for n, l in four])
    return (f"Frame-split timing covers {n8}/{l8} on eight GPUs and {names} on four; "
            f"{equal[0]}/{equal[1]} carries the same $N/P$ and handoff step as the eight-GPU "
            f"setting, and no other $N$ or $L$ was timed (Table~\\ref{{tab:direct}}).")


def warmup_sentence(scenes):
    """Target-campaign multi-GPU settings with runs that had no separate warm-up job, and what that did.

    Only settings of the target campaign; the repeated campaign drops the first job of a launch.
    """
    cold = []
    for scene, data in scenes.items():
        for s in data["settings"]:
            if s["campaign"] != "tgt" or not s["main"]:
                continue
            if any(r["warmup_job"] is False for r in s["runs"]):
                cold.append((scene, s))
    if not cold:
        return ""

    def how_many(s):
        runs = [r for r in s["runs"] if r["warmup_job"] is False]
        return ("both" if len(runs) == len(s["runs"]) == 2
                else f"all {word(len(runs))}" if len(runs) == len(s["runs"])
                else f"{word(len(runs))} of the {word(len(s['runs']))}")

    names = listing(f"{how_many(s)} target runs of {scene} {s['split']} split {config(s)}"
                    if len(s["runs"]) > 1 else f"the target run of {scene} {s['split']} split "
                    f"{config(s)}" for scene, s in cold)
    firsts, slower = [], []
    for scene, s in cold:
        if len(s["runs"]) > 1:
            first, *rest = sorted(s["runs"], key=lambda r: (r["warmup_job"] is not False,
                                                            r["job"], r["run"]))
            slower.append(first["raw_s"] > max(r["raw_s"] for r in rest))
            firsts.append(f"{first['raw_s']:.2f} against {rest[0]['raw_s']:.2f}~s on {scene} "
                          f"{config(s)}")
    text = f"No separate warm-up job preceded {names}."
    if firsts:
        which = ("the first is the slower one" if all(slower) else "the two differ")
        text += (f" Of the runs of a setting, {which} ({'; '.join(firsts)}, raw; runs without "
                 "a warm-up job first), and all are kept in the mean.")
    return text


def long_runs(scenes):
    """(video, setting, run) of every run of the long eight-GPU frame-split settings of the target
    campaign, per video the runs without a separate warm-up job first (then by run directory)."""
    found = []
    for scene, data in scenes.items():
        for setting in data.get("frame_stalls", []):
            if setting["campaign"] != "tgt":
                continue
            runs = sorted(setting["runs"], key=lambda r: (r.get("warmup_job") is not False, r["run"]))
            found += [(scene, setting, run) for run in runs]
    return found


def stalled_runs(scenes):
    """(video, setting, run) of the eight-GPU frame-split runs with a host-side stall."""
    return [(scene, setting, run) for scene, data in scenes.items()
            for setting in data.get("frame_stalls", []) for run in setting["runs"]
            if run["stalls"]]


def span(values, unit="", digits=1):
    low, high = (f"{v:.{digits}f}" for v in (min(values), max(values)))
    return (low if low == high else f"{low}--{high}") + unit


def frames_of(run):
    """Number of frames of a frame-split run, from its file name (``..._c_<frames>_<job>``)."""
    match = re.search(r"_c_(\d+)_", run["path"])
    return int(match[1]) if match else None


def stall_clause(scenes):
    """'k of the n long eight-GPU frame-split runs include host-side stalls' (none, all, or some)."""
    found = long_runs(scenes)
    if not found:
        return ""
    stalled = [x for x in found if x[2]["stalls"]]
    if not stalled:
        return f"none of {word(len(found))} long eight-GPU frame-split runs shows a host-side stall"
    if len(stalled) == len(found) and len(found) > 1:
        return f"all {word(len(found))} long eight-GPU frame-split runs include host-side stalls"
    return (f"{word(len(stalled))} of {word(len(found))} long eight-GPU frame-split runs "
            f"include{'s' * (len(found) == 1)} host-side stalls" if len(found) > 1
            else "the long eight-GPU frame-split run includes host-side stalls")


def warmup_flag(run):
    return {False: "no separate warm-up job", True: "after a separate warm-up job"}.get(
        run.get("warmup_job"), "warm-up job unknown")


def stall_sentence(scenes):
    """The host-side stalls of the long eight-GPU frame-split runs and the runs without them,
    every number from the events files; no cause is given."""
    found = long_runs(scenes)
    if not found:
        return ""
    stalled = [x for x in found if x[2]["stalls"]]
    clean = [x for x in found if not x[2]["stalls"]]
    per_video = listing([f"{word(sum(1 for f in found if f[0] == scene))} on {scene}"
                         for scene in scenes if any(f[0] == scene for f in found)])
    text = (f"Of the {word(len(found))} {span([frames_of(r) for _, _, r in found], digits=0)}-frame "
            f"eight-GPU frame-split runs ({per_video}), {word(len(stalled))} "
            f"include{'s' * (len(stalled) == 1)} host-side stalls")
    if stalled:
        cpu = [e["cpu_ms"] / 1000 for _, _, run in stalled for e in run["stalls"]]
        typical = [run["median_cpu_ms"] / 1000 for _, _, run in stalled]
        pauses = [len(run["pauses_s"]) for _, _, run in stalled]
        longest = max(g for _, _, run in stalled for g in run["pauses_s"])
        stalls = [len(run["stalls"]) for _, _, run in stalled]
        ratio = [e["train_ratio"] for _, _, run in stalled for e in run["stalls"]
                 if e["train_ratio"] is not None]
        workers = [e["worker"] for _, _, run in stalled for e in run["stalls"]]
        main = max(set(workers), key=workers.count)
        where = "; ".join(f"{scene} frames {frame_list(run)}" for scene, _, run in stalled)
        text += (f": a handoff send took {span(cpu, '~s')} on the host (median "
                 f"{span(typical, '~s', 2)}) at {count_span(stalls)} frames of each such run "
                 f"({where}); worker {main} sent {workers.count(main)} of these {len(workers)}, "
                 f"the sending frame trained {span(ratio, TIMES)} the median time, and "
                 f"{span(pauses, digits=0)} adjacent completion gaps per run exceed "
                 f"{windows_pause()}~s (up to {longest:.1f}~s)")
    if clean:
        text += (f". The other {word(len(clean)) + ' ' if len(clean) > 1 else ''}run{'s' * (len(clean) > 1)} "
                 f"({listing(sorted({scene for scene, _, _ in clean}))}) "
                 f"ha{'ve' if len(clean) > 1 else 's'} no send of {windows_stall_s()}~s or more "
                 f"(longest {span([r['max_cpu_ms'] / 1000 for _, _, r in clean], '~s', 2)}) and a "
                 f"longest completion gap of {span([r['max_gap_s'] for _, _, r in clean], '~s', 2)} "
                 f"(median gap {span([r['median_gap_s'] for _, _, r in clean], '~s', 2)}, mean "
                 f"{span([r['mean_gap_s'] for _, _, r in clean], '~s', 2)}, raw)")
        flags = {(bool(r["stalls"]), r.get("warmup_job")) for _, _, r in found}
        if flags <= {(True, False), (False, True)}:
            text += ("; every run with stalls had no separate warm-up job, and every run without "
                     "stalls followed one")
    short = [run for data in scenes.values() for setting in data["frame_stalls"]
             if setting["campaign"] != "tgt" for run in setting["runs"] if not run["stalls"]]
    if short:
        text += f". The {word(len(short))} shorter runs of the repeated campaign show no stall"
    return text + "; the cause was not identified."


def count_span(values):
    """A count or a range of counts ('four', '4--6')."""
    low, high = min(values), max(values)
    return word(low) if low == high else f"{low}--{high}"


def frame_list(run):
    frames = [str(e["frame"]) for e in run["stalls"]]
    return ", ".join(frames[:-1]) + f" and {frames[-1]}" if len(frames) > 1 else frames[0]


def run_facts(label, run):
    """One long run in numbers: its stalls or its longest send, and its adjacent gaps."""
    gaps = (f"{run['gaps']} adjacent completion gaps have median {run['median_gap_s']:.2f}~s, "
            f"mean {run['mean_gap_s']:.2f}~s and maximum {run['max_gap_s']:.2f}~s (raw)")
    if run["stalls"]:
        return (f"{label}: {word(len(run['stalls']))} handoffs took "
                f"{span([e['cpu_ms'] / 1000 for e in run['stalls']], '~s')} "
                f"(frames {frame_list(run)}), against a median of "
                f"{run['median_cpu_ms'] / 1000:.2f}~s; {len(run['pauses_s'])} of its {run['gaps']} "
                f"adjacent completion gaps exceed {windows_pause()}~s "
                f"({span(run['pauses_s'], '~s')}), every other gap is at most "
                f"{run['other_max_s']:.2f}~s, and the raw mean gap {run['mean_gap_s']:.2f}~s is "
                f"{run['mean_gap_s'] / run['median_gap_s']:.1f} times the median "
                f"{run['median_gap_s']:.2f}~s")
    return (f"{label}: no handoff send took {windows_stall_s()}~s or more (longest "
            f"{run['max_cpu_ms'] / 1000:.2f}~s, median {run['median_cpu_ms'] / 1000:.2f}~s); its "
            + gaps)


def stall_appendix(scenes):
    """The appendix paragraph: every long run in numbers, and the short runs for comparison."""
    found = long_runs(scenes)
    if not found:
        return ""
    parts = []
    for scene in scenes:
        runs = [(setting, run) for s, setting, run in found if s == scene]
        if runs:
            facts = [run_facts(f"run {i} ({warmup_flag(run)})", run)
                     for i, (_, run) in enumerate(runs, 1)]
            parts.append(f"On {scene}, " + "; ".join(facts) + ".")
    text = " ".join(parts)
    short = []
    for scene, data in scenes.items():
        cell = next((d for d in data["direct"]["B"] if d["gpus"] == 8), None)
        for setting in data["frame_stalls"]:
            if setting["main"] or not setting["windows"] or cell is None:
                continue
            w = setting["windows"]
            camera_s, camera_median = cell["camera"]["frame_s"], cell["windows"]["camera_median_s"]
            short.append(
                f"on {scene}, the {word(setting['n'])} shorter runs "
                f"({span([frames_of(r) for r in setting['runs']], digits=0)} frames, "
                f"$N/L={setting['steps']}/{setting['release']}$, "
                f"{span([len(r['stalls']) for r in setting['runs']], digits=0)} handoffs above "
                f"{windows_stall_s()}~s) give {seconds(setting['frame_s']['mean'])} in the central "
                f"window ({span(w['central_n'], digits=0)} gaps), {seconds(w['all_s'])} over all "
                f"{span(w['all_n'], digits=0)} gaps and {seconds(w['median_s'])} by the median "
                "gap, all calibrated; over the eight-GPU camera split that is "
                f"{w['central_s'] / camera_s:.2f}{TIMES}, {w['all_s'] / camera_s:.2f}{TIMES} and "
                f"{w['median_s'] / camera_median:.2f}{TIMES}")
    if short:
        text += " For comparison, " + "; ".join(short) + "."
    return text


def windows_pause():
    import windows
    return f"{windows.PAUSE_S:g}"


def windows_stall_s():
    import windows
    return f"{windows.STALL_CPU_MS / 1000:g}"


def slow_repeat_text(entry, scene, short=False):
    slow, other = entry["slow"], entry["others"][0]
    run = lambda r: r["job"].rsplit("-r", 1)[1]
    if short:
        return (f"{scene} {text_config(entry)}: run {run(slow)} was slower, {slow['raw_s']:.2f}~s "
                f"raw against {other['raw_s']:.2f}~s, with \\texttt{{load\\_wait\\_s}} "
                f"{slow['load_wait_s']:.2f} against {other['load_wait_s']:.2f}~s")
    return (f"{scene} {text_config(entry)}, run {run(slow)}: "
            f"{slow['raw_s']:.2f}~s raw against {other['raw_s']:.2f}~s for run {run(other)}, "
            f"with a host-side image wait (\\texttt{{load\\_wait\\_s}}) of "
            f"{slow['load_wait_s']:.2f}~s against {other['load_wait_s']:.2f}~s")


def text_config(entry):
    return rf"{entry['cameras']}{TIMES}{entry['steps']}"


def slow_repeat_sentence(scenes, only_rows=False):
    """The camera runs that are slower than another run of the same setting, and why.

    With ``only_rows`` just those whose setting is a row of the main table.
    """
    entries = []
    for scene, data in scenes.items():
        shown = {(r["gpus"], r["cameras"], r["steps"]) for t in data["targets"].values()
                 for r in t["rows"].values() if r and r["split"] == "camera"}
        for entry in data.get("slow_repeats", []):
            if only_rows and (entry["gpus"], entry["cameras"], entry["steps"]) not in shown:
                continue
            entries.append(slow_repeat_text(entry, scene, short=only_rows))
    if not entries:
        return ""
    return ("A run slower than its repeat stays in the mean: " if only_rows else
            "A run slower than its repeat stays in the mean and is not dropped: ") + "; ".join(
                entries) + "."


def mix_sentence(scenes):
    parts = []
    for scene, data in scenes.items():
        for target in targets.TARGETS:
            rows = data["targets"][target]["rows"]
            for gpus in (4, 8):
                mix, camera = rows[f"mixed{gpus}"], rows[f"camera{gpus}"]
                if not (met(mix) and met(camera)):
                    continue
                change = 100 * (mix["frame_s"]["mean"] / camera["frame_s"]["mean"] - 1)
                how = "longer" if change >= 0 else "shorter"
                parts.append(f"{abs(change):.0f}\\% {how} on {scene} at target {target} on "
                             f"{WORDS[gpus]} GPUs")
    if not parts:
        return ("No video, target and GPU count yet has both a qualifying mix and a qualifying "
                "camera split.")
    return ("Against the camera split on the same number of GPUs, the frame interval of the "
            f"qualifying mix is {listing(parts)}.")


def strong_sentence(scenes):
    parts = []
    for scene, data in scenes.items():
        for target in targets.TARGETS:
            rows = data["targets"][target]["rows"]
            found = []
            for split, _ in PURE_SPLITS:
                four, eight = rows[f"{split}4"], rows[f"{split}8"]
                if met(four) and met(eight):
                    a, b = four["frame_s"]["mean"], eight["frame_s"]["mean"]
                    found.append(f"the {split} split goes from {seconds(a)} ({config(four)}) to "
                                 f"{seconds(b)} ({config(eight)}), ${100 * (b / a - 1):+.0f}$\\%")
            if found:
                parts.append(f"on {scene} at target {target} {listing(found)}")
    if not parts:
        return "No split yet qualifies on both four and eight GPUs at either target."
    return ("From four to eight GPUs, the shortest qualifying timed setting changes as follows "
            "(work per step differs): " + "; ".join(parts) + ".")


def scope_sentence(scenes):
    """Where eight GPUs are no faster than four, and that shorter schedules were not timed."""
    parts = []
    for scene, data in scenes.items():
        rows = data["targets"]["B"]["rows"]
        four, eight = rows["camera4"], rows["camera8"]
        if met(four) and met(eight) and eight["frame_s"]["mean"] >= four["frame_s"]["mean"]:
            parts.append((scene, timed_scope(four, eight, "camera")))
    if not parts:
        return ""
    where = sorted({w for _, w in parts})
    names = listing([s for s, _ in parts])
    untimed = any(d.get("quality_only") for d in scenes.values())
    return (f"With the camera split on {names}, eight GPUs are no faster than four "
            f"{listing(where)}" + ("; shorter schedules were only simulated"
                                   if untimed else "") + ".")


def eight_gpu_verdict(scenes):
    """Target B, eight GPUs against four, per split: where the interval does not shorten.

    A split is named only where both counts qualify and the eight-GPU interval is at least the
    four-GPU one. Camera-split settings of one step count are named by that count.
    """
    parts, scope = [], set()
    for split, _ in PURE_SPLITS:
        names = []
        for scene, data in scenes.items():
            rows = data["targets"]["B"]["rows"]
            four, eight = rows[f"{split}4"], rows[f"{split}8"]
            if met(four) and met(eight) and eight["frame_s"]["mean"] >= four["frame_s"]["mean"]:
                names.append(scene)
                scope.add((split, timed_scope(four, eight, split)))
        if names:
            where = "both videos" if len(names) == len(scenes) > 1 else listing(names)
            parts.append((split, where))
    if not parts:
        return ""
    if len({where for _, where in parts}) == 1:  # the same videos for every split named
        named = listing([f"the {split} split" for split, _ in parts]) + f" on {parts[0][1]}"
    else:
        named = listing([f"the {split} split on {where}" for split, where in parts])
    return ("At target B, eight GPUs are not faster than four (timed settings) for "
            f"{named}.")


def b_change_sentence(scenes):
    """Target B, four to eight GPUs: the change of the frame interval of each split and video."""
    parts = []
    for split, _ in PURE_SPLITS:
        found = []
        for scene, data in scenes.items():
            rows = data["targets"]["B"]["rows"]
            four, eight = rows[f"{split}4"], rows[f"{split}8"]
            if met(four) and met(eight):
                change = 100 * (eight["frame_s"]["mean"] / four["frame_s"]["mean"] - 1)
                found.append(f"{abs(change):.0f}\\% {'longer' if change >= 0 else 'shorter'} "
                             f"on {scene}" if round(abs(change)) else f"unchanged (${change:+.1f}$\\%) "
                             f"on {scene}")
        if found:
            parts.append(f"{listing(found)} for the {split} split")
    if not parts:
        return ""
    return ("From four to eight GPUs at target B, the frame interval is "
            f"{listing(parts)} (Table~\\ref{{tab:targets}}; the timed settings differ in work per "
            "step).")


def unmet_sentence(scenes):
    """Target A: no timed frame-split or mixed-split setting qualifies, and by how much."""
    rows = [row for data in scenes.values() for key in ("frame4", "frame8", "mixed4", "mixed8")
            for row in [data["targets"]["A"]["rows"][key]] if row is not None]
    if not rows or any(met(r) for r in rows):
        return ""
    train = [-r["margins"]["train_psnr"] for r in rows if r["margins"]["train_psnr"] < 0]
    held_out_ok = all(r["margins"]["test_psnr_cc"] >= 0 for r in rows)
    if held_out_ok and len(train) == len(rows):
        why = (f"each meets held-out PSNR and misses training PSNR, by {min(train):.2f}--"
               f"{max(train):.2f}~dB")
    else:
        why = "each misses at least one of the two thresholds"
    return (f"At target A (Table~\\ref{{tab:targets}}), none of the {word(len(rows))} timed "
            f"frame-split and mixed-split settings qualifies: {why}.")


def equal_work_row(data):
    """(best qualifying target-A row, its equal-work ratio) of a video, or None.

    The ratio divides the one-GPU time of the *same* views and steps (the efficiency rows), so it
    does not depend on which baseline the main table uses; it needs that one-GPU run to meet the
    target in emulation. Only a camera split with several views has such a run.
    """
    rows = data["targets"]["A"]["rows"]
    speeds = [r for r in rows.values() if met(r) and r["speedup"]]
    if not speeds:
        return None
    best = max(speeds, key=lambda r: r["speedup"]["mean"])
    if best["split"] != "camera" or best["cameras"] <= 1:
        return None
    work = (best["cameras"], best["steps"])
    one = next((b for b in data.get("view_batches", [])
                if (b["cameras"], b["steps"]) == work), None)
    if not one or not one["quality"] or not targets.qualifies(
            one["quality"], data["reference"], "A", data.get("delta", targets.DELTA)):
        return None
    ratio = next((e["speedup"]["mean"] for e in data.get("efficiency", [])
                  if e["split"] == "camera" and e["gpus"] == best["gpus"]
                  and (e["cameras"], e["steps"]) == work), None)
    return None if ratio is None else (best, ratio)


def equal_work_sentence(scenes):
    """The target-A ratio over one GPU doing the same work: both times measured."""
    found = [(scene, *pair) for scene, data in scenes.items()
             for pair in [equal_work_row(data)] if pair]
    if not found:
        return ""
    values = listing([f"{ratio:.2f}{TIMES} on {scene}" for scene, _, ratio in found])
    cameras = {(row["cameras"], row["steps"]) for _, row, _ in found}
    gpus = {row["gpus"] for _, row, _ in found}
    rows = [row for _, row, _ in found]
    if len(cameras) != 1 or len(gpus) != 1:
        return (f"{values} over one GPU doing the same work (both times measured; "
                f"{work_quality(rows)}).")
    (views, steps), = cameras
    return (f"{values} over one GPU doing the same work ({word(views)} views per step for "
            f"{steps} steps per frame; both times measured; {work_quality(rows)}).")


def lowest_views(data):
    """The lowest ratio of the multi-view single-GPU baselines searched over step counts."""
    rows = [r for r in data.get("view_sensitivity", []) if r["steps"] is not None]
    main = data["targets"]["A"]["rows"].get("camera8")
    if not rows or not met(main) or not main["speedup"]:
        return None
    return min(rows, key=lambda r: r["speedup"])


BASIS_RANK = {"measured": 0, "timed": 1, "interpolated": 2}
BASIS_WORDS = {
    "measured": "timed and scored at their step count",
    "timed": "timed at their step count with interpolated quality",
    "interpolated": "interpolated in quality and time"}


def view_basis(row):
    """How far a multi-view baseline row was run: step count timed and emulated (measured), timed
    only (quality interpolated between emulated step counts), or neither (interpolated)."""
    if row["time_measured"] and row["quality_measured"]:
        return "measured"
    return "timed" if row["time_measured"] else "interpolated"


def hyphenated(words):
    """'four- and eight', 'two-, four- and eight' (the caller adds '-view')."""
    if len(words) == 1:
        return words[0]
    return ", ".join(f"{w}-" for w in words[:-1]) + f" and {words[-1]}"


def conservative_basis(scenes):
    """The weakest basis among the lowest-ratio rows of the interpolated search (short phrase).

    This describes the sensitivity table, not the headline ratio (see ``headline_basis``)."""
    found = [view_basis(low) for low in (lowest_views(d) for d in scenes.values()) if low]
    if not found:
        return ""
    worst = max(found, key=BASIS_RANK.get)
    return {"measured": "measured", "timed": "timed, quality interpolated",
            "interpolated": "estimated"}[worst]


def headline_basis(scenes):
    """Basis of the headline conservative ratio: always ``measured`` (time and quality both from
    runs at the baseline's own step count); empty while no video has such a baseline."""
    return "measured" if any(measured_views(d) for d in scenes.values()) else ""


def views_listing(scenes):
    """'the four- and eight-view ones X, the two-view one Y': every searched view count grouped by
    its basis (the weakest over the videos)."""
    by_views = {}
    for data in scenes.values():
        for r in data.get("view_sensitivity", []):
            if r["steps"] is not None:
                by_views[r["cameras"]] = max(by_views.get(r["cameras"], "measured"),
                                             view_basis(r), key=BASIS_RANK.get)
    groups = {}
    for cameras, basis in sorted(by_views.items()):
        groups.setdefault(basis, []).append(word(cameras))
    parts = [f"the {hyphenated(views)}-view one{'s' * (len(views) > 1)} "
             f"{BASIS_WORDS[basis].replace('their', 'its' if len(views) == 1 else 'their')}"
             for basis, views in sorted(groups.items(), key=lambda kv: BASIS_RANK[kv[0]])]
    return ", ".join(parts)


def conservative_sentence(scenes):
    """The headline target-A ratio: against the fastest single-GPU multi-view baseline whose time
    and quality were both measured (Table~\\ref{tab:targets})."""
    found = [(scene, measured_views(data)) for scene, data in scenes.items()]
    found = [(scene, m) for scene, m in found if m]
    if not found:
        return ""
    values = listing([f"{m['speedup']:.2f}{TIMES} on {scene}" for scene, m in found])
    settings = listing([f"{word(m['cameras'])} views for {m['steps']} steps on {scene}"
                        for scene, m in found])
    return (f"{values} over the fastest single-GPU baseline timed and scored at its own step "
            f"count ({settings}; Table~\\ref{{tab:targets}}).")


def sensitivity_sentence(scenes):
    """If baselines are interpolated between measured step counts, the lowest ratio (appendix)."""
    low = []
    for scene, data in scenes.items():
        row, main = lowest_views(data), measured_views(data)
        if row and main and row["speedup"] < main["speedup"] - 1e-9:
            low.append(f"{row['speedup']:.2f}{TIMES} on {scene}")
    if not low:
        return ""
    return ("Interpolating the baseline between measured step counts instead can leave fewer "
            f"steps (Table~\\ref{{tab:view-sensitivity}}, appendix), and the ratio could then "
            f"fall as low as {listing(low)}.")


def view_low(scenes, scene):
    low = lowest_views(scenes[scene]) if scene in scenes else None
    return "--" if low is None else f"{low['speedup']:.2f}{TIMES}"


def span_range(values):
    """'low--high' of the values to two decimals ('low' when equal), without a unit."""
    if not values:
        return ""
    lo, hi = (f"{x:.2f}" for x in (min(values), max(values)))
    return lo if lo == hi else f"{lo}--{hi}"


def direct_all_range(scenes):
    """Frame-over-camera ratio over every cell and window of target B, no unit (the text adds it)."""
    cells = [d for _, d in direct_cells(scenes)]
    values = [v for c in cells
              for v in (c["ratio"], *((c.get("windows") or {}).get("ratio", {}).values()))]
    return span_range([v for v in values if v is not None])


def equal_work_range(scenes):
    return span_range([pair[1] for data in scenes.values() for pair in [equal_work_row(data)]
                       if pair])


def measured_views(data):
    """The fastest multi-view single-GPU setting timed and scored at its own step count that meets
    target A (the headline baseline), or None."""
    return data.get("measured_views") or None


def conservative_range(scenes):
    """The measured conservative ratios of the videos, 'low--high', no unit."""
    return span_range([m["speedup"] for data in scenes.values()
                       for m in [measured_views(data)] if m])


SOURCE_WORDS = {"hardware": "hardware run", "multi-process": "multi-process run",
                "emulated": "single-GPU emulation"}


def four_gpu_frame(data):
    """The shortest-interval timed four-GPU frame setting of a video (main set of runs), or None."""
    found = [s for s in data["settings"] if s["main"] and s["split"] == "frame" and s["gpus"] == 4]
    return min(found, key=lambda s: s["frame_s"]["mean"]) if found else None


def seeds_of(data, setting):
    """The emulation-seed entry of a frame-split setting's schedule, or None."""
    schedule = f"wfcN{setting['steps']}L{setting['release']}"
    return next((e for e in data.get("seed_spread", []) if e["schedule"] == schedule), None)


def seed_values(entry):
    return ", ".join(f"{v:.3f}" for v in entry["stats"]["test_psnr_cc"]["values"])


def source_agreement(scenes):
    """Where a timed setting has two quality sources, how far the highest differs from emulation."""
    found = []
    for scene, data in scenes.items():
        for s in data["settings"]:
            if not s["main"]:
                continue
            by = {x["source"]: x for x in s["quality"].get("sources", [])}
            if len(by) > 1 and "emulated" in by and s["quality"]["source"] != "emulated":
                found.append((abs(by[s["quality"]["source"]]["test_psnr_cc"]
                                  - by["emulated"]["test_psnr_cc"]), scene, s))
    if not found:
        return ""
    count = {kind: sum(1 for _, _, s in found if s["quality"]["source"] == kind)
             for kind in ("hardware", "multi-process")}
    worst, scene, setting = max(found, key=lambda item: item[0])
    parts = [f"{word(n)} {kind} score{'s' * (n != 1)}" for kind, n in count.items() if n]
    return (f"The {listing(parts)} of timed settings differ from the emulation of the same schedule "
            f"by at most {worst:.3f}~dB in test CC ({scene} {setting['split']} split "
            f"{config(setting)}, {SOURCE_WORDS[setting['quality']['source']]}).")


def per_run_ratios(scenes):
    """Central-window ratio of each long eight-GPU frame-split run to the camera split, in words."""
    parts = []
    for scene, data in scenes.items():
        cell = next((d for d in data["direct"]["B"] if d["gpus"] == 8 and d.get("windows")), None)
        if cell is None or len(cell["windows"]["runs"]) < 2:
            continue
        runs = {r["path"]: r for r in cell["windows"]["runs"]}
        found = [f"{runs[r['path']]['central_cal_s'] / cell['camera']['frame_s']:.2f}{TIMES} "
                 f"({warmup_flag(r)})" for _, _, r in long_runs({scene: data}) if r["path"] in runs]
        parts.append(f"on {scene} {listing(found)}")
    if not parts:
        return ""
    return "Run by run, the central-window ratio is " + "; ".join(parts) + "."


def stall_free_parts(scenes):
    """(video, stall-free ratio, all-run ratio, stall-free runs, runs) of each video whose long
    eight-GPU frame-split runs include some, but not only, runs with a host-side stall."""
    parts = []
    for scene, data in scenes.items():
        cell = next((d for d in data["direct"]["B"] if d["gpus"] == 8 and d.get("windows")), None)
        if cell is None:
            continue
        stalled = {r["path"]: bool(r["stalls"]) for _, _, r in long_runs({scene: data})}
        runs = [r for r in cell["windows"]["runs"] if r["path"] in stalled]
        free = [r for r in runs if not stalled[r["path"]]]
        if not free or len(free) == len(runs):
            continue
        camera = cell["camera"]["frame_s"]
        ratio = sum(r["central_cal_s"] for r in free) / len(free) / camera
        parts.append((scene, f"{ratio:.2f}{TIMES}", f"{cell['ratio']:.2f}{TIMES}", len(free), len(runs)))
    return parts


def stall_free_ratios(scenes):
    """Sensitivity: the eight-GPU central-window ratio over only the long frame-split runs whose events
    show no host-side stall, against the ratio over all of them (the one in Table 2). Every number from
    the saved results and events; empty unless some, but not every, run of a video stalled."""
    parts = stall_free_parts(scenes)
    if not parts:
        return ""
    names = listing([f"{scene} ({word(k)} of {word(n)} runs)" for scene, _, _, k, n in parts])
    only = listing([f"{free} on {scene}" for scene, free, _, _, _ in parts])
    every = listing([f"{full}" for _, _, full, _, _ in parts])
    return (f"Using only the long eight-GPU frame-split runs without a host-side stall, {names}, "
            f"the target-B ratio on eight GPUs is {only}, against {every} over all runs.")


def stall_free_brief(scenes):
    """The stall-free eight-GPU ratios of StallFreeRatios alone ('1.27x on basketball and ...'), for
    the abstract and the introduction; empty when StallFreeRatios is."""
    return listing([f"{free} on {scene}" for scene, free, _, _, _ in stall_free_parts(scenes)])


def long_run_sentence(scenes):
    """The calibrated frame interval of each long eight-GPU frame-split run, with its warm-up flag
    and whether its events show host-side stalls."""
    found = long_runs(scenes)
    if not found:
        return ""
    parts = [f"{scene} {seconds(run['frame_s'])} ({warmup_flag(run)}; "
             f"{'host-side stalls' if run['stalls'] else 'no stall'})" for scene, _, run in found]
    return ("The long eight-GPU frame-split runs have calibrated frame intervals of "
            + listing(parts) + ".")


def frame_four_brief(scenes):
    """One sentence for the introduction: the shortest four-GPU frame setting against target B."""
    parts, replaced = [], []
    for scene, data in scenes.items():
        fast = four_gpu_frame(data)
        if fast is None:
            continue
        margin = (fast["quality"]["test_psnr_cc"] - (data["reference"]["test_psnr_cc"] - targets.DELTA))
        ok = targets.qualifies(fast["quality"], data["reference"], "B")
        parts.append((ok, f"{'meets' if ok else 'misses'} target B on {scene} "
                          f"(${margin:+.3f}$~dB, {SOURCE_WORDS[fast['quality']['source']]})"))
        row = data["targets"]["B"]["rows"]["frame4"]
        if row and (row["steps"], row["release"]) != (fast["steps"], fast["release"]):
            replaced.append(f"{scene} uses {config(row)}")
    if not parts:
        return ""
    fast = four_gpu_frame(next(iter(scenes.values())))
    text = (f"The shortest timed four-GPU frame split, {config(fast)}, "
            + " and ".join(p for _, p in sorted(parts, key=lambda x: not x[0])))
    if replaced:
        text += f"; the four-GPU frame row of {listing(replaced)} instead"
    return text + "."


def frame_four_note(scenes):
    """The shortest timed four-GPU frame setting against target B: its margin from the highest
    quality source, the emulation seeds, and the row that stands in for it if it misses."""
    parts, replaced = [], []
    for scene, data in scenes.items():
        fast = four_gpu_frame(data)
        if fast is None:
            continue
        reference = data["reference"]["test_psnr_cc"] - targets.DELTA
        margin = fast["quality"]["test_psnr_cc"] - reference
        ok = targets.qualifies(fast["quality"], data["reference"], "B")
        text = (f"{'meets' if ok else 'misses'} target B on {scene} in a "
                f"{SOURCE_WORDS[fast['quality']['source']]} (test CC {fast['quality']['test_psnr_cc']:.3f}~dB, "
                f"${margin:+.3f}$~dB against the threshold {reference:.3f}")
        seeds = seeds_of(data, fast)
        if seeds:
            n = len(seeds["seeds"])
            below = n - seeds["meets"]["B"]
            text += (f"; emulation seeds {', '.join(map(str, seeds['seeds']))}: {seed_values(seeds)}, "
                     f"mean {seeds['stats']['test_psnr_cc']['mean']:.3f}~dB, "
                     f"{'none' if below == 0 else word(below)} of {word(n)} below it")
        parts.append(text + ")")
        row = data["targets"]["B"]["rows"]["frame4"]
        if row and (row["steps"], row["release"]) != (fast["steps"], fast["release"]):
            replaced.append(f"{scene} takes {config(row)} ({seconds(row['frame_s']['mean'])})")
    if not parts:
        return ""
    fast = four_gpu_frame(next(iter(scenes.values())))
    text = (f"The four-GPU frame split at its shortest timed setting, {config(fast)}, "
            + "; it ".join(parts))
    if replaced:
        text += (f". Where it misses, the four-GPU frame row is the next timed setting that "
                 f"qualifies: {listing(replaced)}")
    return text + "."


def seed_summary(scenes):
    """What the camera-order seeds do: the widest test-CC range of any schedule, and the schedules
    whose target-B verdict differs between seeds."""
    entries = [(scene, e) for scene, d in scenes.items() for e in d.get("seed_spread", [])]
    if not entries:
        return ""
    ranges = [(e["stats"]["test_psnr_cc"]["max"] - e["stats"]["test_psnr_cc"]["min"], scene, e)
              for scene, e in entries]
    widest, scene, entry = max(ranges, key=lambda r: r[0])
    split = [f"{scene} {schedule_name(e)}" for scene, e in entries
             if 0 < e["meets"]["B"] < len(e["seeds"])]
    text = (f"Over {word(min(len(e['seeds']) for _, e in entries))}"
            f"{'' if len({len(e['seeds']) for _, e in entries}) == 1 else ' or more'} seeds, the test "
            f"CC of a schedule varies by at most {widest:.3f}~dB ({scene} {schedule_name(entry)}).")
    if split:
        text += (" The seeds disagree on target B for " + listing(split) + ".")
    else:
        text += " Every seed of every schedule gives the same target-B verdict."
    return text


def schedule_name(entry):
    """Configuration of a seed-table entry in the notation of the tables."""
    if entry["split"] == "frame":
        return f"{entry['steps']}/{entry['release']}"
    if entry["split"] == "mixed":
        return config({**entry, "groups": round(entry["steps"] / entry["release"])})
    return config(entry)


def b_baseline_note(scenes):
    """The interpolated target-B baseline: between which measured step counts it lies, and the
    smallest measured step count that meets the target (its runs), with the four- and eight-GPU camera
    ratios against it."""
    parts = []
    for scene, data in scenes.items():
        one = data["targets"]["B"]["baseline"]
        if (not one or one["kind"] != "sequential" or not any(one["interpolated"].values())
                or len(one["timed_steps"]) != 2):
            continue
        low, high = one["timed_steps"]
        curve = {p["steps"]: p for p in data["sequential_curve"]}
        threshold = data["reference"]["test_psnr_cc"] - targets.DELTA
        meeting = [t for t in data["sequential_times"] if t["steps"] in curve
                   and targets.qualifies(curve[t["steps"]], data["reference"], "B")]
        text = (f"The {scene} target-B baseline, {one['steps']} sequential steps, is interpolated "
                f"between two measured settings, {low} steps")
        if low in curve:
            text += f" (test CC ${curve[low]['test_psnr_cc'] - threshold:+.3f}$~dB against the threshold)"
        text += f" and {high} steps"
        if high in curve:
            text += f" (${curve[high]['test_psnr_cc'] - threshold:+.3f}$~dB)"
        text += ", each timed and emulated, in quality and in time"
        if meeting:
            first = min(meeting, key=lambda t: t["steps"])
            rows = data["targets"]["B"]["rows"]
            n = first["frame_s"]["n"]
            text += (f"; the smallest measured step count that meets target B is {first['steps']} "
                     f"({seconds(first['frame_s']['mean'])}, {word(n)} run{'s' * (n > 1)})")
            against = [f"{word(g)}-GPU camera split {p0_spread(first, rows[f'camera{g}'])}"
                       for g in (4, 8) if met(rows[f"camera{g}"])]
            if against:
                text += f", against which the {listing(against)} faster"
        parts.append(text)
    return ". ".join(parts) + ("." if parts else "")


def p0_spread(first, row):
    """The mean over a row's runs of a single-GPU time over each run's interval."""
    values = [first["frame_s"]["mean"] / r["frame_s"] for r in row["runs"]]
    return f"is {sum(values) / len(values):.2f}{TIMES}"


def untimed_camera_note(scenes):
    """A shorter four-GPU camera schedule meets target B in emulation but was not timed."""
    found = []
    for scene, data in scenes.items():
        row = data["targets"]["B"]["rows"]["camera4"]
        if not met(row):
            continue
        for c in data["simulated"]:
            if (c["split"] == "camera" and c["gpus"] == 4 and c["meets"]["B"]
                    and c["steps"] < row["steps"]):
                found.append((scene, c, row))
    if not found:
        return ""
    parts = [f"{scene}'s {c['cameras']}$\\times${c['steps']} schedule "
             f"(${c['margins']['test_psnr_cc']:+.3f}$~dB) against the timed {config(row)}"
             for scene, c, row in found]
    return ("In emulation a shorter four-GPU camera split also meets target B, "
            f"{listing(parts)}, but it was not timed on four GPUs.")


def hardware_sentence(scenes):
    """Which A100 model every timed setting of Tables 1 and 2 ran on, and the baselines that differ."""
    models = sorted({n for d in scenes.values() for s in d["settings"] if s["main"]
                     for n in s["gpu_names"]})
    if not models:
        return ""
    text = []
    if len(models) == 1:
        text.append(f"Every timed multi-GPU setting of Tables~\\ref{{tab:direct}} and "
                    f"\\ref{{tab:targets}} ran on {models[0]}")
    else:
        text.append("The timed multi-GPU settings ran on " + listing(models))
    unequal = []
    for scene, data in scenes.items():
        for d in (c for c in data.get("direct", {}).get("B", [])):
            names = {split: {n for s in data["settings"] if s["main"] and s["split"] == split
                             and (s["gpus"], s["steps"], s["release"], s["cameras"])
                             == (d["gpus"], d[split]["steps"], d[split]["release"],
                                 d[split]["cameras"]) for n in s["gpu_names"]}
                     for split in ("camera", "frame")}
            if names["camera"] != names["frame"]:
                unequal.append(f"{scene} on {word(d['gpus'])} GPUs")
    if len(models) == 1 and not unequal:
        text[0] += ", so both splits of every pair of Table~\\ref{tab:direct} share one GPU model"
    elif unequal:
        text.append("the two splits of a pair differ in GPU model for " + listing(unequal))
    other = []
    for scene, data in scenes.items():
        for target in targets.TARGETS:
            one = data["targets"][target]["baseline"]
            if one and not set(one["gpu_names"]) <= set(models):
                other.append(f"{scene} target {target} ({config(one)}, from runs on "
                             f"{listing(sorted(one['gpu_names']))})")
    sentence = "; ".join(text) + "."
    if other:
        sentence += (" The single-GPU baselines ran on the same model except "
                     f"{listing(other)}, whose timings are calibrated to the others (Appendix~\\ref{{sec:app-targets}}).")
    return sentence


def margin_text(value):
    return f"${value:+.3f}$"


def quality_only_sentence(scenes):
    """Camera schedules shorter than any timed one, which exist as quality only."""
    parts = []
    for scene, data in scenes.items():
        found = data.get("quality_only", [])
        if not found:
            continue

        def item(c):
            return (f"{word(c['cameras'])} views, {c['steps']} steps "
                    f"({margin_text(c['margins']['test_psnr_cc'])} dB)")

        meets = [item(c) for c in found if c["meets"]["B"]]
        misses = [item(c) for c in found if not c["meets"]["B"]]
        clause = []
        if meets:
            clause.append(f"{listing(meets)} meet{'s' * (len(meets) == 1)} target B")
        if misses:
            clause.append(f"{listing(misses)} {'does' if len(misses) == 1 else 'do'} not")
        parts.append(f"on {scene}, " + " and ".join(clause))
    if not parts:
        return ""
    return ("\\paragraph{Shorter schedules without time.} "
            "Emulation also covers camera schedules shorter than any timed one, with these "
            "held-out margins: " + "; ".join(parts) + ". They have no multi-GPU time and are "
            "not drawn in Figure~\\ref{fig:targets}.")


def schedule_group(found, steps):
    """Camera counts of the schedules with this many steps, as 'four or eight views for 31 steps'."""
    views = [word(c["cameras"]) for c in sorted(found, key=lambda c: c["cameras"])
             if c["steps"] == steps]
    return f"{' or '.join(views)} views for {steps} steps"


def camera_candidates(data):
    """Camera schedules with a held-out verdict: every timed setting and every untimed shorter one."""
    found = [{"cameras": s["cameras"], "steps": s["steps"],
              "meets": {t: targets.qualifies(s["quality"], data["reference"], t)
                        for t in targets.TARGETS}}
             for s in data["settings"] if s["split"] == "camera" and s["main"]]
    found += [{"cameras": c["cameras"], "steps": c["steps"], "meets": c["meets"]}
              for c in data.get("quality_only", [])]
    unique = {(c["cameras"], c["steps"]): c for c in found}
    return list(unique.values())


def step_bounds_sentence(scenes):
    """Shortest camera schedule that meets target B and longest that misses it, per video.

    Over the timed camera settings and the emulated schedules shorter than any timed one.
    """
    meets, misses = [], []
    for scene, data in scenes.items():
        found = camera_candidates(data)
        hit = [c for c in found if c["meets"]["B"]]
        miss = [c for c in found if not c["meets"]["B"]]
        if hit:
            meets.append(f"{schedule_group(hit, min(c['steps'] for c in hit))} on {scene}")
        if miss:
            misses.append(f"{schedule_group(miss, max(c['steps'] for c in miss))} on {scene}")
    if not (meets or misses):
        return ""
    parts = []
    if meets:
        parts.append(f"the shortest to meet target B is {listing(meets)}")
    if misses:
        parts.append(f"the longest to miss it is {listing(misses)}")
    return ("Of the timed camera settings and the shorter emulated schedules, "
            + "; ".join(parts) + " (Section~\\ref{sec:target-b}).")


def view_sensitivity_sentence(scenes):
    """How far the target-A speedup moves if multi-view baselines were interpolated between the
    measured step counts (the measured baseline is the headline)."""
    for scene, data in scenes.items():
        rows = [r for r in data.get("view_sensitivity", []) if r["steps"] is not None]
        main = measured_views(data)
        if not rows or not main:
            continue
        low = min(rows, key=lambda r: r["speedup"])
        if low["speedup"] >= main["speedup"] - 1e-9:
            continue
        return (f"If the single-GPU baseline were instead interpolated between measured step "
                f"counts, the speedup of {scene} target A would fall from {main['speedup']:.2f}{TIMES} "
                f"(measured, {word(main['cameras'])} views, {main['steps']} steps) to "
                f"{low['speedup']:.2f}{TIMES} ({word(low['cameras'])} views, {low['steps']} steps; "
                f"Table~\\ref{{tab:view-sensitivity}}; "
                f"{BASIS_WORDS[view_basis(low)].replace('their', 'its')} for that row).")
    return ""


def delta_sentence(scenes):
    """How the four-GPU camera-split speedup moves when every threshold is relaxed together."""
    parts, falling = [], True
    for scene, data in scenes.items():
        rows = data.get("delta_sensitivity", [])
        if not rows or any(r["baseline"] is None or r["speedup"] is None for r in rows):
            continue
        first, last = rows[0], rows[-1]
        falling &= all(a["speedup"] >= b["speedup"] for a, b in zip(rows, rows[1:]))
        parts.append(f"from {first['speedup']:.2f}{TIMES} to {last['speedup']:.2f}{TIMES} on {scene}")
    if not parts:
        return ""
    rows = next(iter(scenes.values()))["delta_sensitivity"]
    verb = "lowers" if falling else "changes"
    return (f"Relaxing $\\delta$ at target B from {rows[0]['delta']:.3f} to {rows[-1]['delta']:.3f}~dB "
            f"{verb} the four-GPU camera-split speedup {listing(parts)} (Table~\\ref{{tab:delta}} "
            "gives all three values). This moves every threshold together, unlike the per-row "
            "tolerances of Appendix~\\ref{sec:app-tolerance}.")


def card(name):
    return name.removeprefix("NVIDIA ").replace("_", r"\_")


def table_rows(scenes):
    """(video, target, row key, row) of every filled row of the main table."""
    for scene, data in scenes.items():
        for target in targets.TARGETS:
            for key, row in data["targets"][target]["rows"].items():
                if row is not None:
                    yield scene, target, key, row


def limits_sentence(scenes):
    text = []
    rows = list(table_rows(scenes))
    emulated = sorted({(s, config(r), r["split"]) for s, _, _, r in rows
                       if r["quality"]["source"] == "emulated"})
    multi = sorted({(s, config(r), r["split"]) for s, _, _, r in rows
                    if r["quality"]["source"] == "multi-process"})
    text.append("Single-GPU qualities, and the reference both targets are set from, come from "
                "single-GPU emulation" + (
                    "; so do these multi-GPU rows: " + listing(
                        f"{scene} {split} split {cfg}" for scene, cfg, split in emulated)
                    if emulated else "") + ".")
    if multi:
        text.append("These multi-GPU rows take their quality from a multi-process run on one GPU "
                    "(gradients summed across processes, not GPUs): " + listing(
                        f"{scene} {split} split {cfg}" for scene, cfg, split in multi) + ".")
    once = sorted({(s, config(r), r["split"]) for s, _, _, r in rows if r["frame_s"]["n"] == 1})
    if once:
        text.append("These multi-GPU rows rest on one timing run: " + listing(
            f"{scene} {split} split {cfg}" for scene, cfg, split in once) + ".")
    few = sorted({(s, config(r), r["split"], r["samples"]) for s, _, _, r in rows
                  if r["samples"] < 10})
    for scene, cfg, split, samples in few:
        text.append(f"The {scene} {split}-split interval of {cfg} rests on {samples} "
                    "steady-state frame intervals.")
    interpolated = [
        f"{scene} target {target} ({d['targets'][target]['baseline']['steps']} steps)"
        for scene, d in scenes.items() for target in targets.TARGETS
        if d["targets"][target]["baseline"]
        and d["targets"][target]["baseline"]["interpolated"]["quality"]
        and d["targets"][target]["baseline"]["interpolated"]["time"]]
    if interpolated:
        text.append("The single-GPU baselines of " + listing(interpolated) + " are interpolated "
                    "in quality and time between measured step counts.")
    singles = [t for d in scenes.values() for t in (*d["sequential_times"], *d["view_batches"])]
    if singles and all(t["frame_s"]["n"] == 1 for t in singles):
        text.append("Each single-GPU time is one run ($n=1$), so single-GPU baselines carry no "
                    "spread.")
    elif any(t["frame_s"]["n"] == 1 for t in singles):
        text.append("Some single-GPU times are one run.")
    return " ".join(text)


def jump_sentence(entries):
    """Why ratios of the tolerance table jump: near-equal rows on different baselines."""
    found = []
    for mix in entries:
        if not mix["split"].startswith("Mix"):
            continue
        for camera in entries:
            if (camera["split"], camera["scene"], camera["gpus"]) != (
                    "Camera", mix["scene"], mix["gpus"]):
                continue
            if abs(camera["test_cc"] - mix["test_cc"]) >= JUMP_QUALITY_DB:
                continue
            for index, eps in enumerate(p0_text.EPSILONS):
                a, b = (p0_text.ratio(e, index) for e in (camera, mix))
                kinds = [e["baselines"][index] for e in (camera, mix)]
                if a is None or b is None or kinds[0] == kinds[1] or None in kinds:
                    continue
                found.append((max(a, b) / min(a, b), eps, camera, mix, a, b, kinds))
    if not found:
        return ""
    _, eps, camera, mix, a, b, kinds = max(found, key=lambda item: item[0])
    names = [p0_text.VIEWS.get(k, k) for k in kinds]
    return (f"There, on {camera['scene'].lower()} at $\\epsilon={eps}$~dB, the "
            f"{WORDS[camera['gpus']]}-GPU camera split (test CC {camera['test_cc']:.3f}~dB) reads "
            f"{a:.2f}{TIMES} and the ${p0_text.mixes(mix).strip('$')}$ mix "
            f"({mix['test_cc']:.3f}~dB) {b:.2f}{TIMES}, because the first divides by {names[0]} "
            f"and the second by {names[1]}.")


def efficiency_sentence(scenes):
    parts = []
    for scene, data in scenes.items():
        values = [100 * r["efficiency"]["mean"] for r in data["efficiency"]
                  if r["split"] == "camera" and r["steps"] != 62]
        if values:
            low, high = (f"{v:.0f}" for v in (min(values), max(values)))
            parts.append(f"{low if low == high else low + '--' + high}\\% on {scene}")
    if not parts:
        return ""
    return ("At the step counts of the target runs, the equal-work efficiency of the camera split is "
            f"{listing(parts)}.")


def mix_range(scenes):
    """'low--high\\%' when the qualifying mix has a longer frame interval than the camera split
    on every video, target and GPU count where both qualify (no unit when they disagree)."""
    changes = []
    for data in scenes.values():
        for target in targets.TARGETS:
            rows = data["targets"][target]["rows"]
            for gpus in (4, 8):
                mix, camera = rows[f"mixed{gpus}"], rows[f"camera{gpus}"]
                if met(mix) and met(camera):
                    changes.append(100 * (mix["frame_s"]["mean"] / camera["frame_s"]["mean"] - 1))
    if not changes or min(changes) < 0:
        return ""
    lo, hi = (f"{x:.0f}" for x in (min(changes), max(changes)))
    return (lo if lo == hi else f"{lo}--{hi}") + "\\%"


def model_error(model):
    held = (model or {}).get("held_out_validation", {}).get("interval", {})
    error = held.get("mean_absolute_relative_error")
    return "" if error is None else f"{100 * error:.1f}\\%"


def model_sentence(model):
    """The cost model's held-out interval error, or nothing without its saved validation."""
    held = (model or {}).get("held_out_validation", {}).get("interval", {})
    error = held.get("mean_absolute_relative_error")
    if error is None:
        return ""
    return ("A model with timing calibrated on one and two GPUs estimates the frame interval of "
            f"held-out settings with {100 * error:.1f}\\% mean absolute relative error.")


# --- number-only macros for handwritten sentences (one number, range, or count each) ----------

def stall_free_value(scenes, scene):
    """The stall-free eight-GPU target-B ratio of one video, no unit ('--' if there is none)."""
    found = [free for name, free, _, _, _ in stall_free_parts(scenes) if name == scene]
    return found[0].replace(TIMES, "") if found else "--"


def unmet_range(scenes):
    """'low--high' dB by which the timed target-A frame and mixed settings miss training PSNR, or ''
    unless every such setting meets held-out PSNR and misses training PSNR (as unmet_sentence)."""
    rows = [row for data in scenes.values() for key in ("frame4", "frame8", "mixed4", "mixed8")
            for row in [data["targets"]["A"]["rows"][key]] if row is not None]
    if not rows or any(met(r) for r in rows):
        return ""
    if not all(r["margins"]["test_psnr_cc"] >= 0 > r["margins"]["train_psnr"] for r in rows):
        return ""
    train = [-r["margins"]["train_psnr"] for r in rows]
    lo, hi = f"{min(train):.2f}", f"{max(train):.2f}"
    return lo if lo == hi else f"{lo}--{hi}"


def stall_counts(scenes):
    """(stalled, all) long eight-GPU frame-split runs, as words."""
    found = long_runs(scenes)
    if not found:
        return "--", "--"
    return word(sum(1 for x in found if x[2]["stalls"])), word(len(found))


def seed_max(scenes):
    """The widest test-CC range over seeds of any schedule, dB."""
    entries = [e for d in scenes.values() for e in d.get("seed_spread", [])]
    if not entries:
        return ""
    return f"{max(e['stats']['test_psnr_cc']['max'] - e['stats']['test_psnr_cc']['min'] for e in entries):.3f}"


def w20_numbers(scenes):
    stalled, runs = stall_counts(scenes)
    return {
        "StallFreeBb": stall_free_value(scenes, "basketball"),
        "StallFreeJg": stall_free_value(scenes, "juggle"),
        "AUnmetRange": unmet_range(scenes),
        "StalledRuns": stalled,
        "LongRuns": runs,
        "SeedMax": seed_max(scenes),
    }


def cell_name(scene, gpus):
    return PREFIX[scene] + WORDS[gpus].capitalize()


def value_range(values, digits=2):
    """'low--high' of rounded values, one value when they round alike; '--' when there is none."""
    if not values:
        return "--"
    low, high = (f"{f(values):.{digits}f}" for f in (min, max))
    return low if low == high else f"{low}--{high}"


CELLS = [(scene, gpus) for scene in PREFIX for gpus in (4, 8)]


def counted(items):
    """A count in words, or '--' when there is nothing to count (no data)."""
    return word(len(items)) if items else "--"


def transport_macros(scenes):
    """frame settings timed with both transports (targets.transport_comparison). Per video and
    GPU count the interval through host memory and GPU to GPU and their ratio; over all of them the
    ranges of the ratio and of the median send and receive times, and the host-side stalls. The
    names are the same with or without data ('--' where there is none)."""
    found = {(scene, t["gpus"]): t for scene, d in scenes.items() for t in d.get("transports", [])}
    out = {}
    for scene, gpus in CELLS:
        name = cell_name(scene, gpus)
        t = found.get((scene, gpus))
        out[f"Trans{name}Config"] = "--" if t is None else f"{t['steps']}/{t['release']}"
        out[f"Trans{name}Host"] = "--" if t is None else decimal(t["queue"]["frame_s"]["mean"])
        out[f"Trans{name}Gpu"] = "--" if t is None else decimal(t["d2d"]["frame_s"]["mean"])
        out[f"Trans{name}Speed"] = "--" if t is None else f"{t['speedup']:.2f}"
    every = list(found.values())
    out["TransCount"] = counted(every)
    out["TransSpeedRange"] = value_range([t["speedup"] for t in every])
    for transport, label in (("queue", "Host"), ("d2d", "Gpu")):
        for key, short in (("send_ms", "Send"), ("recv_ms", "Recv")):
            values = [t[transport][key] for t in every if t[transport][key] is not None]
            out[f"Trans{short}{label}Range"] = value_range(values, 1 if transport == "d2d" else 0)
        runs = [r for t in every for r in t[transport]["runs"]]
        out[f"TransStalls{label}"] = ("--" if not every
                                      else word(sum(t[transport]["stalls"] for t in every)))
        out[f"TransStallRuns{label}"] = ("--" if not every
                                         else word(sum(1 for r in runs if r["stalls"])))
        out[f"TransRuns{label}"] = counted(runs)
    return out


def even(cell):
    """A same-GPU-count case is about even when its calibrated and raw ratios lie on either side
    of one (or on it)."""
    return min(cell["ratio"], cell["raw_ratio"]) <= 1 <= max(cell["ratio"], cell["raw_ratio"])


def eleven_outcome(scenes):
    """Spec 6 of with the frame split's row allowed to use the GPU-to-GPU handoff, 'flip' if
    any same-GPU-count ratio (calibrated, central window) is below one, else 'narrow' if any is
    below its queue-only value, else 'none'; with the cases of a flip in words. Without any case
    '--' (sections/outcome.tex then typesets the untested text)."""
    cells = [(scene, c) for scene, d in scenes.items() for c in d.get("eleven", [])]
    if not cells:
        return "--", ""
    below = [(scene, c) for scene, c in cells if c["ratio"] < 1]
    if below:
        where = listing([f"on {word(c['gpus'])} GPUs on {scene}" for scene, c in below])
        return "flip", where
    if any(c["queue_ratio"] is not None and c["ratio"] < c["queue_ratio"] for _, c in cells):
        return "narrow", ""
    return "none", ""


def closest_missed_camera(data, gpus, target="B"):
    """The timed camera setting on `gpus` GPUs with the shortest interval among those that miss the
    target but are faster than the row's setting, or None."""
    row = data["targets"][target]["rows"].get(f"camera{gpus}")
    found = [s for s in data["settings"] if s["main"] and s["split"] == "camera"
             and s["gpus"] == gpus and not targets.qualifies(s["quality"], data["reference"], target)
             and (row is None or s["frame_s"]["mean"] < row["frame_s"]["mean"])]
    return min(found, key=lambda s: s["frame_s"]["mean"]) if found else None


def eleven_macros(scenes):
    """The outcome switch value, the queue-only and current ratio of every same-GPU-count case, its
    raw ratio, and the counts of cases where the camera split is faster or the two are about even."""
    outcome, where = eleven_outcome(scenes)
    out = {"ElevenOutcome": outcome, "ElevenFlipWhere": where}
    cells = {(scene, d["gpus"]): d for scene, d in direct_cells(scenes)}
    eleven = {(scene, c["gpus"]): c for scene, d in scenes.items() for c in d.get("eleven", [])}
    for scene, gpus in CELLS:
        name = cell_name(scene, gpus)
        d, c = cells.get((scene, gpus)), eleven.get((scene, gpus))
        out[f"DirectRaw{name}"] = "--" if d is None else f"{d['raw_ratio']:.2f}"
        out[f"DirectRuns{name}"] = "--" if d is None else word(len(d.get("frame_runs", [])))
        out[f"ElevenQueue{name}"] = ("--" if c is None or c["queue_ratio"] is None
                                     else f"{c['queue_ratio']:.2f}")
        out[f"Eleven{name}"] = "--" if c is None else f"{c['ratio']:.2f}"
        data = scenes.get(scene, {})
        # The queue runs of the same frame setting, as the run-to-run spread of a close case.
        same = next((t for t in data.get("transports", []) if t["gpus"] == gpus), None)
        out[f"ElevenQueueRuns{name}"] = ("--" if same is None else value_range(
            [r["frame_s"] for r in same["queue"]["runs"]]))
        missed = closest_missed_camera(data, gpus) if c is not None else None
        out[f"ElevenCamMiss{name}Config"] = config(missed)
        out[f"ElevenCamMiss{name}Margin"] = ("--" if missed is None else
                                             f"{-targets.margins(missed['quality'], data['reference'])['test_psnr_cc']:.4f}")
    ahead = [d for d in cells.values() if not even(d) and d["ratio"] > 1]
    level = [d for d in cells.values() if even(d)]
    behind = [d for d in cells.values() if not even(d) and d["ratio"] < 1]
    out["DirectCases"] = counted(list(cells.values()))
    out["DirectCameraFaster"] = "--" if not cells else word(len(ahead))
    out["DirectEven"] = "--" if not cells else word(len(level))
    out["DirectFrameFaster"] = "--" if not cells else word(len(behind))
    out["DirectAheadRange"] = value_range([d["ratio"] for d in ahead])
    return out


def measured_baseline_macros(scenes):
    """Speedups over the fastest single-GPU candidate measured in both quality and time
    (targets.measured_baseline), for comparison with the baseline of rule 4."""
    out = {}
    for scene in PREFIX:
        data = scenes.get(scene)
        for target in targets.TARGETS:
            found = data["targets"][target] if data else {}
            one, alt = found.get("baseline"), found.get("measured_baseline")
            name = PREFIX[scene] + target
            out[f"Measured{name}Config"] = config(alt)
            out[f"Measured{name}Interval"] = "--" if alt is None else decimal(alt["frame_s"])
            out[f"Measured{name}Runs"] = "--" if alt is None else word(alt["n"])
            for key in ("camera4", "camera8"):
                speed = alt and alt["speedups"].get(key)
                out[f"Measured{name}{ROW_NAMES[key]}Speed"] = "--" if not speed else times(speed)
    return out


def delta_numbers(scenes):
    """the numbers of DeltaSentence for the text: the smallest and largest delta (dB) and, per
    video, the four-GPU camera-split speedup at target B with each; '--' where there is none."""
    out = {"DeltaLow": "--", "DeltaHigh": "--"}
    for scene in PREFIX:
        rows = scenes.get(scene, {}).get("delta_sensitivity", [])
        if rows and any(r["speedup"] is not None for r in rows):
            out["DeltaLow"], out["DeltaHigh"] = f"{rows[0]['delta']:.3f}", f"{rows[-1]['delta']:.3f}"
        for index, name in ((0, "Low"), (-1, "High")):
            speed = rows[index]["speedup"] if rows else None
            out[f"Delta{PREFIX[scene]}{name}"] = "--" if speed is None else f"{speed:.2f}"
            row = rows[index]["camera4"] if rows else None
            out[f"Delta{PREFIX[scene]}{name}Config"] = (
                "--" if speed is None or row is None else row["config"].replace("x", TIMES))
    return out


def equal_work_efficiency(scenes):
    """the equal-work efficiency (%) of the rows of EqualWorkRange, as a range."""
    values = []
    for data in scenes.values():
        pair = equal_work_row(data)
        if pair:
            best = pair[0]
            values += [e["efficiency"]["mean"] * 100 for e in data.get("efficiency", [])
                       if e["split"] == "camera" and e["gpus"] == best["gpus"]
                       and (e["cameras"], e["steps"]) == (best["cameras"], best["steps"])]
    return value_range(values, 0)


def macros(scenes, entries, model=None):
    return {
        "Delta": f"{targets.DELTA:.2f}",
        **number_macros(scenes),
        "RefSentence": reference_sentence(scenes),
        "AResult": result_sentence(scenes, "A"),
        "BResult": result_sentence(scenes, "B"),
        "OriginalSentence": original_sentence(scenes),
        "CampaignSentence": campaign_sentence(scenes),
        "AbstractB": held_out_abstract(scenes),
        "AbstractA": both_abstract(scenes),
        **direct_macros(scenes),
        "AbstractScope": scope_sentence(scenes),
        "QualityOnlySentence": quality_only_sentence(scenes),
        "DeltaSentence": delta_sentence(scenes),
        "MixSentence": mix_sentence(scenes),
        "StrongSentence": strong_sentence(scenes),
        "EfficiencySentence": efficiency_sentence(scenes),
        "Limits": limits_sentence(scenes),
        "IntervalVariant": interval_variant_sentence(scenes),
        "StepBounds": step_bounds_sentence(scenes),
        "ViewSensitivity": view_sensitivity_sentence(scenes),
        "ASensitivity": sensitivity_sentence(scenes),
        "AbstractScaling": eight_gpu_verdict(scenes),
        "BChange": b_change_sentence(scenes),
        "AUnmet": unmet_sentence(scenes),
        "AEqualWork": equal_work_sentence(scenes),
        "AConservative": conservative_sentence(scenes),
        "HardwareSentence": hardware_sentence(scenes),
        "DirectAllRange": direct_all_range(scenes),
        "EqualWorkRange": equal_work_range(scenes),
        "ConservativeRange": conservative_range(scenes),
        "ConservativeBasis": headline_basis(scenes),
        "FrameFourNote": frame_four_note(scenes),
        "FrameFourBrief": frame_four_brief(scenes),
        "SeedSummary": seed_summary(scenes),
        "LongRunSentence": long_run_sentence(scenes),
        "StallClause": stall_clause(scenes),
        "PerRunRatios": per_run_ratios(scenes),
        "StallFreeRatios": stall_free_ratios(scenes),
        "StallFreeBrief": stall_free_brief(scenes),
        "DirectFourRange": direct_range_on(scenes, 4),
        "DirectEightRange": direct_range_on(scenes, 8),
        "SourceAgreement": source_agreement(scenes),
        "BBaselineNote": b_baseline_note(scenes),
        "UntimedCameraNote": untimed_camera_note(scenes),
        "ViewLowBb": view_low(scenes, "basketball"),
        "ViewLowJg": view_low(scenes, "juggle"),
        "FrameBudget": frame_budget_sentence(scenes),
        "WarmupSentence": warmup_sentence(scenes),
        "StallSentence": stall_sentence(scenes),
        "StallAppendix": stall_appendix(scenes),
        "SlowRepeats": slow_repeat_sentence(scenes),
        "SlowRepeatsRows": slow_repeat_sentence(scenes, only_rows=True),
        "Jump": jump_sentence(entries),
        "ModelSentence": model_sentence(model),
        "MixLonger": mix_range(scenes),
        "ModelError": model_error(model),
        **w20_numbers(scenes),
        **transport_macros(scenes),
        **eleven_macros(scenes),
        **measured_baseline_macros(scenes),
        **delta_numbers(scenes),
        "EqualWorkEff": equal_work_efficiency(scenes),
    }


def write(out, scenes, entries, model=None):
    lines = ["% Generated by scripts/target_text.py; sources in figures/targets.json."]
    # The % keeps the line end from adding a space to a paragraph still open at the \input.
    lines += [rf"\gdef\tgt{name}{{{value}}}%" for name, value in macros(scenes, entries, model).items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
