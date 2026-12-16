"""Tables, figure and data files of the fixed-target comparison (rules: scripts/targets.py)."""

import json

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

from make_all import Inputs, decimal, plt, save_figure, table
import setup_env
import taogs_profile
import target_text as text
import targets


EMULATED = r"$^{\ddagger}$"
MULTIPROCESS = r"$^{\P}$"
INTERPOLATED = r"$^{\dagger}$"
SIMULATED = r"$^{\mathrm{s}}$"
TIMES = r"$\times$"
ROW_LABELS = {"camera4": "Camera, 4", "camera8": "Camera, 8", "frame4": "Frame, 4",
              "frame8": "Frame, 8", "mixed4": "Mixed, 4", "mixed8": "Mixed, 8"}
SPLIT_NAMES = {"camera": "Camera", "frame": "Frame", "mixed": "Mixed"}
CAMPAIGN_NAMES = {"p0": "repeated", "tgt": "target"}
METRIC_LABELS = {"test_psnr_cc": "Test CC (dB)", "train_psnr": "Training (dB)"}
COLUMNS = 10
# Colour and marker of each series of the figure; hollow markers are 4 GPUs, filled ones 8.
SERIES = {"camera": ("Camera split", "#0072B2", "s"), "frame": ("Frame split", "#D55E00", "^"),
          "mixed": ("Mixed split", "#009E73", "D")}


CAMPAIGN_MARKS = {"p0": "r", "tgt": "t"}


def campaign_mark(campaigns):
    """Subscript naming the run set of a timing: r repeated runs, t target runs (both if mixed)."""
    letters = ",".join(sorted({CAMPAIGN_MARKS[c] for c in campaigns}))
    return rf"$_{{\mathrm{{{letters}}}}}$" if letters else ""


def baseline_campaigns(data, one):
    """Run sets of the single-GPU timings a baseline is read from (or interpolated between)."""
    if one["kind"] == "views":
        return [b["campaign"] for b in data["view_batches"]
                if (b["cameras"], b["steps"]) == (one["cameras"], one["steps"])]
    return [t["campaign"] for t in data["sequential_times"] if t["steps"] in one["timed_steps"]]


def mark(quality):
    """Superscript of a quality source: emulated, multi-process; hardware (the highest) is unmarked."""
    return {"emulated": EMULATED, "multi-process": MULTIPROCESS}.get(quality["source"], "")


def spread_cell(value, suffix=""):
    if value is None:
        return "--"
    if value["sd"] is None:
        return f"{value['mean']:.2f}{suffix}"
    if value["sd"] < 0.005:  # below the displayed precision
        return rf"{value['mean']:.2f}{{\scriptsize$\pm{{<}}0.01$}}{suffix}"
    return rf"{value['mean']:.2f}{{\scriptsize$\pm${value['sd']:.2f}}}{suffix}"


def quality_cells(quality, found, target):
    """Value and margin of both metrics; a margin the target does not require is bracketed."""
    cells = []
    for metric in ("test_psnr_cc", "train_psnr"):
        margin = f"${found[metric]:+.3f}$"
        if metric not in targets.TARGETS[target]:
            margin = f"({margin})"
        cells += [decimal(quality[metric]), margin]
    return cells


def baseline_cells(data, target):
    one = data["targets"][target]["baseline"]
    original = data["original"]
    if one is None:
        return ["One GPU, fastest", *["--"] * (COLUMNS - 1)]
    ratio = None if original is None else {
        "mean": original["frame_s"]["mean"] / one["frame_s"], "sd": None}
    n = (len(one["paths"]) if one["kind"] == "views"
         else min(t["frame_s"]["n"] for t in data["sequential_times"]
                  if t["steps"] in one["timed_steps"]))
    interpolated = INTERPOLATED if any(one["interpolated"].values()) else ""
    return ["One GPU, fastest", text.config(one) + EMULATED + interpolated,
            *quality_cells(one["quality"], one["margins"], target), decimal(one["frame_s"]),
            str(n), f"1.00{TIMES}", spread_cell(ratio, TIMES)]


def setting_cells(key, row, target, data):
    """One row. A row that does not qualify gets SIMULATED on its configuration when an emulated
    schedule of the same split and GPU count, which no timed setting corresponds to, does."""
    label = ROW_LABELS[key]
    _, split, gpus = next(r for r in targets.ROWS if r[0] == key)
    simulated = (not text.met(row)) and targets.simulation_meets(data, target, split, gpus)
    if row is None:
        return [label, "--" + (SIMULATED if simulated else ""), *["--"] * (COLUMNS - 2)]
    cells = [label, text.config(row) + mark(row["quality"]) + (SIMULATED if simulated else ""),
             *quality_cells(row["quality"], row["margins"], target),
             spread_cell(row["frame_s"]), str(row["frame_s"]["n"])]
    if not row["met"]:
        return [*cells, r"\multicolumn{2}{c}{\emph{unmet}}"]
    return [*cells, spread_cell(row["speedup"], TIMES),
            spread_cell(row["speedup_original"], TIMES)]


def main_table(out, scenes):
    rows = []
    for scene in targets.SCENES:
        data = scenes.get(scene)
        for target, metrics in targets.TARGETS.items():
            title = f"{scene.capitalize()}, target {target}"
            if data is None:
                rows.append([rf"\multicolumn{{{COLUMNS}}}{{@{{}}l}}{{\emph{{{title}: no data}}}}"])
                continue
            limits = [f"{name} $\\ge{data['reference'][m] - targets.DELTA:.3f}$"
                      for m, name in (("test_psnr_cc", "test"), ("train_psnr", "train"))
                      if m in metrics]
            original = data["original"]
            timed = "--" if original is None else f"{original['frame_s']['mean']:.2f}~s"
            title += (f" ({', '.join(limits)}~dB; original "
                      rf"$1\times{targets.ORIGINAL_STEPS}$: {timed}"
                      + ("" if data["targets"][target]["baseline"]
                         else "; no usable single-GPU baseline") + ")")
            head = rf"\multicolumn{{{COLUMNS}}}{{@{{}}l}}{{\emph{{{title}}}}}"
            rows.append([("\\midrule\n" if rows else "") + head])
            rows.append(baseline_cells(data, target))
            rows += [setting_cells(key, data["targets"][target]["rows"][key], target, data)
                     for key, _, _ in targets.ROWS]
    headings = [["Split, GPUs", "Config.", "Test CC", "Margin", "Train", "Margin", "Frame", "$n$",
                 r"\multicolumn{2}{c}{Speedup over}"],
                ["", "", "(dB)", "(dB)", "(dB)", "(dB)", "(s)", "", "one GPU", "original"]]
    table(out, "@{}llrrrrrrrr@{}", headings, rows)


def compact_cells(key, row, target, data):
    """Configuration with its quality mark, interval and speedup of one setting (or its absence)."""
    _, split, gpus = next(r for r in targets.ROWS if r[0] == key)
    simulated = (not text.met(row)) and targets.simulation_meets(data, target, split, gpus)
    if row is None:
        return ["--" + (SIMULATED if simulated else ""), "--", "--"]
    one = data["targets"][target]["baseline"]
    flag = INTERPOLATED if one is not None and any(one["interpolated"].values()) else ""
    cells = [text.config(row) + mark(row["quality"]) + (SIMULATED if simulated else ""),
             decimal(row["frame_s"]["mean"]) + campaign_mark([row["campaign"]])]
    return cells + ([r"\emph{unmet}"] if not row["met"]
                    else [f"{row['speedup']['mean']:.2f}{TIMES}{flag}" if row["speedup"] else "--"])


def compact_table(out, scenes):
    """Table 1 of the text: the timed setting of every split and GPU count, per video and target.

    Configuration (with the quality mark), calibrated seconds per frame, and the speedup over the
    one-GPU baseline (interpolated baselines flagged). Margins, spreads and run counts stay in the
    full table of the appendix; the numbers are the same.
    """
    rows = []
    for scene in targets.SCENES:
        data = scenes.get(scene)
        if data is None:
            rows.append([f"{scene.capitalize()}: no data", *["--"] * 6])
            continue
        lines = [("One GPU", baseline_compact(data, "A"), baseline_compact(data, "B"))]
        lines += [(ROW_LABELS[key],
                   compact_cells(key, data["targets"]["A"]["rows"][key], "A", data),
                   compact_cells(key, data["targets"]["B"]["rows"][key], "B", data))
                  for key, _, _ in targets.ROWS]
        for index, (label, a, b) in enumerate(lines):
            first = scene.capitalize() if index == 0 else ""
            rows.append([("\\midrule\n" if index == 0 and rows else "") + first,
                         label, *a, *b])
    headings = [["", "", r"\multicolumn{3}{c}{Target A (held-out and training)}",
                 r"\multicolumn{3}{c}{Target B (held-out only)}"],
                ["Video", "Split, GPUs", "Config.", "Frame (s)", "Speedup",
                 "Config.", "Frame (s)", "Speedup"]]
    table(out, "@{}llrrrrrr@{}", headings, rows)


def baseline_compact(data, target):
    one = data["targets"][target]["baseline"]
    if one is None:
        return ["--", "--", "--"]
    interpolated = INTERPOLATED if any(one["interpolated"].values()) else ""
    return [text.config(one) + EMULATED + interpolated,
            decimal(one["frame_s"]) + campaign_mark(baseline_campaigns(data, one)), f"1.00{TIMES}"]


def caption(out, scenes):
    """What the table caption adds: single-GPU runs are single (the text describes each baseline)."""
    note = ""
    singles = [t for d in scenes.values() for t in (*d["sequential_times"], *d["view_batches"])]
    if singles and all(t["frame_s"]["n"] == 1 for t in singles):
        note = "Each single-GPU time, hence each baseline $n$, is one run."
    slow = text.slow_repeat_sentence(scenes, only_rows=True)
    out.write_text(rf"\def\tgtnote{{{note}{' ' if note and slow else ''}{slow}}}" + "\n",
                   encoding="utf-8")


def config_cell(setting):
    return text.config(setting) + mark(setting["quality"])


def yes_no(quality, reference, target):
    return "yes" if targets.qualifies(quality, reference, target) else "no"


def settings_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        for s in data["settings"]:
            quality = s["quality"]
            rows.append([
                scene.capitalize(), CAMPAIGN_NAMES[s["campaign"]] + ("" if s["main"] else "$^{*}$"),
                SPLIT_NAMES[s["split"]], str(s["gpus"]), config_cell(s),
                decimal(quality["test_psnr_cc"]), decimal(quality["train_psnr"]),
                *(yes_no(quality, data["reference"], t) for t in targets.TARGETS),
                str(s["frame_s"]["n"]), str(s["samples"]), spread_cell(s["frame_s"]),
                spread_cell(s["raw_s"])])
    table(out, "@{}llllrrrrrrrrr@{}",
          [["Scene", "Campaign", "Split", "$P$", "Config.", "Test", "Train", "A", "B", "$n$",
            "Int.", "Cal. (s)", "Raw (s)"]], rows)


def single_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        candidates = [(text.config({"cameras": 1, "steps": t["steps"]}), t,
                       targets.quality_at(data["sequential_curve"], t["steps"]))
                      for t in data["sequential_times"]]
        candidates += [(text.config(b), b, b["quality"]) for b in data["view_batches"]]
        for label, entry, quality in candidates:
            rows.append([
                scene.capitalize(), label, CAMPAIGN_NAMES[entry["campaign"]],
                str(entry["frame_s"]["n"]), spread_cell(entry["frame_s"]),
                spread_cell(entry["raw_s"]),
                decimal(quality and quality["test_psnr_cc"]),
                decimal(quality and quality["train_psnr"]),
                *(yes_no(quality, data["reference"], t) if quality else "--"
                  for t in targets.TARGETS)])
    table(out, "@{}lllrrrrrrr@{}",
          [["Scene", "Run", "Campaign", "$n$", "Cal. (s)", "Raw (s)", "Test", "Train", "A", "B"]],
          rows)


def efficiency_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        for r in sorted(data["efficiency"], key=lambda r: (r["split"], r["gpus"], r["steps"])):
            rows.append([
                scene.capitalize(), f"{SPLIT_NAMES[r['split']]}, {r['gpus']}", text.config(r),
                decimal(r["one_gpu_s"]), spread_cell(r["speedup"], TIMES),
                f"{100 * r['efficiency']['mean']:.0f}\\%"])
    if not rows:
        rows.append(["--"] * 6)
    table(out, "@{}lllrrr@{}", [["Scene", "Split", "Config.", "1 GPU (s)", "Speedup", "Eff."]],
          rows)


def gap_counts(values):
    """Number of gaps per run as one value, or a range when the runs differ."""
    values = sorted(set(values))
    return str(values[0]) if len(values) == 1 else f"{values[0]}--{values[-1]}"


def setting_of(data, d, split):
    """The timed setting of a direct comparison (split, GPU count, steps, release)."""
    side = d[split]
    return next(s for s in data["settings"]
                if s["main"] and (s["split"], s["gpus"], s["steps"], s["release"], s["cameras"],
                                  s["transport"])
                == (split, d["gpus"], side["steps"], side["release"], side["cameras"],
                    side.get("transport")))


def both_marks(data, d, split):
    """Run set letter of a setting (r repeated, t target), then the superscript quality mark."""
    setting = setting_of(data, d, split)
    quality = mark(setting["quality"])
    return CAMPAIGN_MARKS[setting["campaign"]] + quality


def direct_table(out, scenes):
    """Same-GPU-count comparison at target B: both pure splits qualify, no baseline involved.

    Frame over camera interval under three sampling windows of the frame split (central window,
    every adjacent gap, median adjacent gap), then the number of adjacent gaps per frame-split
    run in the central window and in all completions.
    """
    rows = []
    for scene, d in text.direct_cells(scenes):
        found = d.get("windows")

        def ratio(name, found=found, central=f"{d['ratio']:.2f}"):
            """A window's ratio, with its spread over the frame-split runs where there are several."""
            if not found or name not in found["ratio"]:
                return "--"
            return spread_cell({"mean": found["ratio"][name],
                                "sd": found["ratio_sd"].get(name)}, TIMES)

        every, median = ratio("all"), ratio("median")
        gaps = "--" if not found else (
            f"{gap_counts(found['central_n'])}/{gap_counts(found['all_n'])}")
        rows.append([scene.capitalize(), str(d["gpus"]),
                     f"{text.config(d['camera'])} ({decimal(d['camera']['frame_s'])})",
                     f"{text.config(d['frame'])} ({decimal(d['frame']['frame_s'])})",
                     spread_cell({"mean": d["ratio"], "sd": (found or {}).get("ratio_sd", {}).get(
                         "central")}, TIMES), every, median, gaps,
                     f"{both_marks(scenes[scene], d, 'camera')}/{both_marks(scenes[scene], d, 'frame')}"])
    if not rows:
        rows.append(["--"] * 9)
    table(out, "@{}lrrrrrrrr@{}",
          [["Video", "$P$", "Camera (s)", "Frame (s)", "Central", "All-gap", "Median", "Gaps",
            "Camera/frame"],
           ["", "", "", "", "ratio", "ratio", "ratio", "per run", "runs, quality"]], rows)


def model(name):
    """A100 model of a GPU name without the family: 'SXM4-80GB', '80GB PCIe'."""
    return name.removeprefix("NVIDIA ").removeprefix("A100").strip(" -")


def model_cell(*settings):
    """A100 model of each side (camera, then frame); one value when they agree."""
    found = [", ".join(model(n) for n in s["gpu_names"]) or "--" for s in settings if s]
    if not found:
        return "--"
    return found[0] if len(set(found)) == 1 else " / ".join(found)


# the two tables of the text, without run-set or quality marks. Every number is the one of the
# full tables of the appendix (same analysed data, same rounding); the quality source is a word.
SOURCE_WORDS = {"hardware": "hardware", "multi-process": "multi-process", "emulated": "emulation"}


def source_cell(*qualities):
    """Quality source of each side (camera, then frame) in words; one word when they agree."""
    words = [SOURCE_WORDS[q["source"]] for q in qualities if q]
    if not words:
        return "--"
    return words[0] if len(set(words)) == 1 else " / ".join(words)


def direct_main_table(out, scenes):
    """Table of the text for the same-GPU-count comparison at target B: both configurations with
    their calibrated seconds per frame, the central-window ratio (frame over camera interval, the
    camera split's throughput over the frame split's), the quality sources, and, where some long
    frame-split runs stalled on the host, the ratio without them (its number macro; the Note column
    is left out when no cell has one). The other
    windows, spreads, gap counts and run sets stay in the full table (``direct_table``)."""
    rows = []
    free = {scene for scene, _, _, _, _ in text.stall_free_parts(scenes)}
    previous = None
    for scene, d in text.direct_cells(scenes):
        data = scenes[scene]
        note = ""
        if d["gpus"] == 8 and scene in free:
            note = (rf"stalled runs included; \tgtStallFree{text.PREFIX[scene]}{{}}{TIMES} "
                    "without")
        first = scene != previous
        rows.append([("\\midrule\n" if first and rows else "")
                     + (scene.capitalize() if first else ""), str(d["gpus"]),
                     text.config(d["camera"]), decimal(d["camera"]["frame_s"]),
                     text.config(d["frame"]), decimal(d["frame"]["frame_s"]),
                     f"{d['ratio']:.2f}{TIMES}",
                     source_cell(*(setting_of(data, d, s)["quality"] for s in ("camera", "frame"))),
                     model_cell(*(setting_of(data, d, s) for s in ("camera", "frame"))),
                     note])
        previous = scene
    if not rows:
        rows.append(["--"] * 10)
    heads = ["Video", "$P$", "Config.", "Frame (s)", "Config.", "Frame (s)", "Ratio", "Quality",
             "A100", "Note"]
    # Without any stalled cell (every eight-GPU frame side free of host-side stalls) the Note
    # column would be empty: leave it out.
    if not any(row[-1] for row in rows):
        rows = [row[:-1] for row in rows]
        heads = heads[:-1]
    table(out, "@{}lrrrrrr" + "l" * (len(heads) - 7) + "@{}",
          [["", "", r"\multicolumn{2}{c}{Camera split}", r"\multicolumn{2}{c}{Frame split}",
            *[""] * (len(heads) - 6)], heads], rows)


def row_key(split, gpus):
    return next(key for key, s, g in targets.ROWS if (s, g) == (split, gpus))


def frame_meets(row, target):
    """'yes', or 'no' with the shortfall of the closest timed frame-split setting (its smallest
    required margin, dB, as in the full table), or 'untimed'."""
    if row is None:
        return "untimed"
    if row["met"]:
        return "yes"
    short = min(row["margins"][m] for m in targets.TARGETS[target])
    return f"no (${short:+.2f}$)"


def targets_main_table(out, scenes):
    """Table of the text for both targets: per video, target and GPU count, the fastest qualifying
    timed camera-split setting with its calibrated seconds per frame and speedup over the single-GPU
    baseline (named in the caption, ``baseline_note``), whether the frame split on as many GPUs meets
    the target (otherwise by how much its closest timed setting misses), and the quality sources.
    Mixed splits, margins, spreads and run counts stay in the full table (``main_table``)."""
    rows = []
    counts = sorted({g for _, split, g in targets.ROWS if split == "camera"})
    for scene in targets.SCENES:
        data = scenes.get(scene)
        if data is None:
            rows.append([scene.capitalize(), *["--"] * 8])
            continue
        lines = []
        for target in targets.TARGETS:
            for index, gpus in enumerate(counts):
                found = data["targets"][target]["rows"]
                camera, frame = found[row_key("camera", gpus)], found[row_key("frame", gpus)]
                if camera is None:
                    cells = ["--", "--", "--"]
                else:
                    cells = [text.config(camera), decimal(camera["frame_s"]["mean"]),
                             r"\emph{unmet}" if not camera["met"] else
                             f"{camera['speedup']['mean']:.2f}{TIMES}" if camera["speedup"]
                             else "--"]
                lines.append([target if index == 0 else "", str(gpus), *cells,
                              frame_meets(frame, target),
                              source_cell(camera and camera["quality"],
                                          frame and frame["quality"]),
                              model_cell(camera, frame)])
        for index, line in enumerate(lines):
            first = scene.capitalize() if index == 0 else ""
            rows.append([("\\midrule\n" if index == 0 and rows else "") + first, *line])
    table(out, "@{}llrrrrlll@{}",
          [["", "", "", r"\multicolumn{3}{c}{Camera split}", "Frame split", "", ""],
           ["Video", "Target", "$P$", "Config.", "Frame (s)", "Speedup", "meets (dB)", "Quality",
            "A100"]],
          rows)


def baseline_note(out, scenes):
    """\\tabtargetsnote: the single-GPU baseline of each video and target in one sentence, flagging
    the ones interpolated in quality or time (the full table marks them with a dagger instead)."""
    items = []
    for scene in targets.SCENES:
        data = scenes.get(scene)
        if data is None:
            continue
        cells = []
        for target in targets.TARGETS:
            one = data["targets"][target]["baseline"]
            if one is None:
                cells.append(f"none at {target}")
                continue
            how = [k for k in ("quality", "time") if one["interpolated"][k]]
            ends = sorted({*one.get("timed_steps", []), *([] if not one["interpolated"]["quality"] else
                                                  text.quality_ends(data, one))})
            cells.append(f"{text.config(one)} at {target}"
                         + (f", interpolated in {' and '.join(how)} between the measured "
                            f"{text.listing([str(e) for e in ends])} steps" if how else ""))
        items.append(f"{scene} {text.listing(cells)}")
    note = ("" if not items else
            "Speedup: over the single-GPU baseline of that video and target (cameras "
            rf"$\times$ steps, emulated quality, timed unless stated): {'; '.join(items)}.")
    out.write_text(rf"\def\tabtargetsnote{{{note}}}" + "\n", encoding="utf-8")


# the full fixed-target table moved into the text (Table 3). The rows and numbers are those of
# ``main_table`` (same analysed data, same rounding); the quality source is a word and the A100 model
# a column, so only the interpolation and emulation-only marks remain, defined in \tabtargetsbodynote.
BODY_COLUMNS = COLUMNS + 2


def body_cells(key, row, target, data):
    """``setting_cells`` without the quality mark on the configuration, plus quality and A100."""
    cells = setting_cells(key, row, target, data)
    if row is None:
        return [*cells, "--", "--"]
    cells[1] = cells[1].replace(mark(row["quality"]), "", 1)
    return [*cells, source_cell(row["quality"]), model_cell(row)]


def body_baseline_cells(data, target):
    cells = baseline_cells(data, target)
    one = data["targets"][target]["baseline"]
    if one is None:
        return [*cells, "--", "--"]
    cells[1] = cells[1].replace(EMULATED, "", 1)
    return [*cells, source_cell(one["quality"]), model_cell(one)]


def body_table(out, scenes):
    """Table 3 of the text: every split and GPU count of both targets on both videos (the rows of
    ``main_table``), with the quality source in words and the A100 model of the timing runs."""
    rows = []
    for scene in targets.SCENES:
        data = scenes.get(scene)
        for target, metrics in targets.TARGETS.items():
            title = f"{scene.capitalize()}, target {target}"
            if data is None:
                rows.append([rf"\multicolumn{{{BODY_COLUMNS}}}{{@{{}}l}}{{\emph{{{title}: no data}}}}"])
                continue
            limits = [f"{name} $\\ge{data['reference'][m] - targets.DELTA:.3f}$"
                      for m, name in (("test_psnr_cc", "test"), ("train_psnr", "train"))
                      if m in metrics]
            original = data["original"]
            timed = "--" if original is None else f"{original['frame_s']['mean']:.2f}~s"
            title += (f" ({', '.join(limits)}~dB; original "
                      rf"$1\times{targets.ORIGINAL_STEPS}$: {timed}"
                      + ("" if data["targets"][target]["baseline"]
                         else "; no usable single-GPU baseline") + ")")
            head = rf"\multicolumn{{{BODY_COLUMNS}}}{{@{{}}l}}{{\emph{{{title}}}}}"
            rows.append([("\\midrule\n" if rows else "") + head])
            rows.append(body_baseline_cells(data, target))
            rows += [body_cells(key, data["targets"][target]["rows"][key], target, data)
                     for key, _, _ in targets.ROWS]
    headings = [["Split, $P$", "Config.", "Test", "Margin", "Train", "Margin", "Frame", "$n$",
                 r"\multicolumn{2}{c}{Speedup over}", "Quality", "A100"],
                ["", "", "(dB)", "(dB)", "(dB)", "(dB)", "(s)", "", "one GPU", "original", "", ""]]
    table(out, "@{}llrrrrrrrrll@{}", headings, rows)


def body_note(out, scenes):
    """\\tabtargetsbodynote: the definition of each mark Table 3 uses (only those it uses), and the slow
    repeats of its rows. The interpolated baseline is named with the step counts it lies between."""
    parts = []
    interpolated = []
    for scene in targets.SCENES:
        data = scenes.get(scene)
        if data is None:
            continue
        for target in targets.TARGETS:
            one = data["targets"][target]["baseline"]
            if one is None or not any(one["interpolated"].values()):
                continue
            how = [k for k in ("quality", "time") if one["interpolated"][k]]
            ends = sorted({*one.get("timed_steps", []), *([] if not one["interpolated"]["quality"]
                                                         else text.quality_ends(data, one))})
            interpolated.append(f"in {' and '.join(how)} between the measured "
                                f"{text.listing([str(e) for e in ends])} steps ({scene} {target})")
    if interpolated:
        parts.append(f"{INTERPOLATED}: single-GPU baseline interpolated "
                     f"{'; '.join(interpolated)}.")
    simulated = any(targets.simulation_meets(data, target, split, gpus)
                    and not text.met(data["targets"][target]["rows"][key])
                    for data in scenes.values() for target in targets.TARGETS
                    for key, split, gpus in targets.ROWS)
    if simulated:
        parts.append(f"{SIMULATED}: no timed setting meets the target, but an emulated, untimed "
                     r"schedule of that split and $P$ does (Table~\ref{tab:tgt-simulated}).")
    slow = text.slow_repeat_sentence(scenes, only_rows=True)
    if slow:
        parts.append(slow)
    out.write_text(rf"\def\tabtargetsbodynote{{{' '.join(parts)}}}" + "\n", encoding="utf-8")


TRANSPORT_NAMES = {"queue": "host memory", "d2d": "GPU to GPU"}


def ms(value, digits):
    return "--" if value is None else f"{value:.{digits}f}"


def transport_table(out, scenes):
    """every frame setting timed with both handoff transports. Per transport the run
    set, the number of runs, the calibrated frame interval (spread over runs), the mean over runs of
    each run's median handoff send and receive time (events), and the host-side stalls (a handoff
    send of at least 1 s on the host) and pauses (a completion gap above 5 s), summed over runs."""
    rows = []
    for scene, data in scenes.items():
        for t in data.get("transports", []):
            for index, transport in enumerate(targets.TRANSPORTS):
                e = t[transport]
                rows.append([
                    scene.capitalize() if index == 0 else "", str(t["gpus"]) if index == 0 else "",
                    f"{t['steps']}/{t['release']}" if index == 0 else "", TRANSPORT_NAMES[transport],
                    CAMPAIGN_MARKS[e["campaign"]], str(e["frame_s"]["n"]), spread_cell(e["frame_s"]),
                    ms(e["send_ms"], 1), ms(e["recv_ms"], 1), str(e["stalls"]), str(e["pauses"])])
    if not rows:
        rows.append(["--"] * 11)
    table(out, "@{}lrrllrrrrrr@{}", [
        ["Video", "$P$", "$N/L$", "Handoff", "Set", "$n$", "Frame (s)", "Send (ms)", "Recv (ms)",
         "Stalls", "Pauses"]], rows)


def transport_main_table(out, scenes):
    """per frame setting timed with both transports, the calibrated frame interval through
    host memory and GPU to GPU, their ratio, the median handoff send time and the host-side stalls."""
    rows = []
    for scene, data in scenes.items():
        for t in data.get("transports", []):
            q, d = t["queue"], t["d2d"]
            rows.append([scene.capitalize(), str(t["gpus"]), f"{t['steps']}/{t['release']}",
                         decimal(q["frame_s"]["mean"]), decimal(d["frame_s"]["mean"]),
                         f"{t['speedup']:.2f}{TIMES}", f"{ms(q['send_ms'], 0)} / {ms(d['send_ms'], 1)}",
                         f"{q['stalls']} / {d['stalls']}"])
    if not rows:
        rows.append(["--"] * 8)
    table(out, "@{}lrrrrrrr@{}", [
        ["", "", "", r"\multicolumn{2}{c}{Frame (s)}", "", "Send (ms)", "Stalls"],
        ["Video", "$P$", "$N/L$", "Host", "GPU", "Ratio", "host / GPU", "host / GPU"]], rows)


def delta_table(out, scenes):
    rows = []
    for scene, data in scenes.items():
        for r in data["delta_sensitivity"]:
            one = r["baseline"]
            row = r["camera4"]
            rows.append([
                scene.capitalize(), f"{r['delta']:.3f}",
                "--" if one is None else text.config(one),
                "--" if one is None else decimal(one["frame_s"]),
                "--" if row is None or not row["met"] else decimal(row["frame_s"]),
                "--" if r["speedup"] is None else f"{r['speedup']:.2f}{TIMES}"])
    if not rows:
        rows.append(["--"] * 6)
    table(out, "@{}lrrrrr@{}", [["Video", "$\\delta$ (dB)", "Baseline", "(s)", "Camera 4 (s)",
                                 "Speedup"]], rows)


BASIS_NAMES = {"measured": "measured", "timed": "time only", "interpolated": "interpolated"}


def view_table(out, scenes):
    """Multi-view single-GPU baselines found by searching step counts; ``Basis`` says whether the
    step count was timed and scored (measured), only timed, or interpolated in both."""
    rows = []
    for scene, data in scenes.items():
        for r in data["view_sensitivity"]:
            if r["steps"] is None:
                rows.append([scene.capitalize(), str(r["cameras"]), "--", "--", "--", "--", "--",
                             "--"])
                continue
            rows.append([
                scene.capitalize(), str(r["cameras"]), str(r["steps"]),
                "--".join(map(str, r["quality_steps"])), "--".join(map(str, r["time_steps"])),
                BASIS_NAMES[text.view_basis(r)], decimal(r["frame_s"]),
                f"{r['speedup']:.2f}{TIMES}"])
    if not rows:
        rows.append(["--"] * 8)
    table(out, "@{}lrrrrlrr@{}", [["Video", "Views", "Steps", "Quality from", "Time from",
                                   "Basis", "1 GPU (s)", "Ratio"]], rows)


def seed_table(out, scenes):
    """Emulation seeds of every schedule that has several: mean, minimum and maximum of test CC
    and training PSNR over the seeds, and how many seeds meet target B (and A)."""
    rows = []
    for scene, data in scenes.items():
        thresholds = {m: data["reference"][m] - targets.DELTA for m in targets.mg.METRICS}
        for e in data.get("seed_spread", []):
            split = {"sequential": "One GPU", "camera": "Camera", "frame": "Frame",
                     "mixed": "Mixed"}[e["split"]]
            n = len(e["seeds"])
            cells = [cell for m in ("test_psnr_cc", "train_psnr")
                     for cell in (decimal(e["stats"][m]["mean"]), decimal(e["stats"][m]["min"]),
                                  decimal(e["stats"][m]["max"]))]
            rows.append([scene.capitalize(), split, text.schedule_name(e), str(n), *cells,
                         f"{e['meets']['B']}/{n}", f"{e['meets']['A']}/{n}"])
    if not rows:
        rows.append(["--"] * 12)
    table(out, "@{}lllrrrrrrrrr@{}", [
        ["", "", "", "", r"\multicolumn{3}{c}{Test CC (dB)}", r"\multicolumn{3}{c}{Training (dB)}",
         r"\multicolumn{2}{c}{Seeds meeting}"],
        ["Video", "Split", "Config.", "Seeds", "Mean", "Min", "Max", "Mean", "Min", "Max", "B", "A"]],
        rows)


def simulated_table(out, scenes):
    """Emulated schedules of four and eight GPUs without a timed setting, with margins."""
    rows = []
    for scene, data in scenes.items():
        for c in sorted(data["simulated"], key=lambda c: (c["split"], c["gpus"], c["steps"])):
            rows.append([
                scene.capitalize(), SPLIT_NAMES[c["split"]], str(c["gpus"]), c["schedule"],
                f"${c['margins']['test_psnr_cc']:+.3f}$", f"${c['margins']['train_psnr']:+.3f}$",
                *("yes" if c["meets"][t] else "no" for t in targets.TARGETS)])
    if not rows:
        rows.append(["--"] * 8)
    table(out, "@{}lllrrrrr@{}", [["Video", "Split", "$P$", "Schedule", "Test", "Train", "A", "B"]],
          rows)


def figure_data(scenes):
    result = {}
    for scene, data in scenes.items():
        points = []
        for t in data["sequential_times"]:
            quality = targets.quality_at(data["sequential_curve"], t["steps"])
            if quality:
                points.append({"series": "sequential", "gpus": 1, "cameras": 1,
                               "steps": t["steps"], "seconds": t["frame_s"]["mean"],
                               **{m: quality[m] for m in targets.mg.METRICS},
                               "quality_paths": quality["paths"],
                               "timing_paths": [r["path"] for r in t["runs"]]})
        for b in data["view_batches"]:
            if b["quality"]:
                points.append({"series": "views", "gpus": 1, "cameras": b["cameras"],
                               "steps": b["steps"], "seconds": b["frame_s"]["mean"],
                               **{m: b["quality"][m] for m in targets.mg.METRICS},
                               "quality_paths": b["quality"]["paths"],
                               "timing_paths": [r["path"] for r in b["runs"]]})
        for s in data["settings"]:
            if s["main"]:
                points.append({"series": s["split"], "gpus": s["gpus"], "cameras": s["cameras"],
                               "steps": s["steps"], "release": s["release"],
                               "seconds": s["frame_s"]["mean"],
                               **{m: s["quality"][m] for m in targets.mg.METRICS},
                               "quality_source": s["quality"]["source"],
                               "quality_paths": s["quality"]["paths"],
                               "timing_paths": [r["path"] for r in s["runs"]]})
        result[scene] = {
            "reference": data["reference"], "delta": targets.DELTA,
            "thresholds": {m: data["reference"][m] - targets.DELTA for m in targets.mg.METRICS},
            "points": points}
    return result


def draw(ax, points, metric):
    sequential = sorted((p for p in points if p["series"] == "sequential"),
                        key=lambda p: p["steps"])
    if sequential:
        ax.plot([p["seconds"] for p in sequential], [p[metric] for p in sequential],
                color="#222222", marker="o", markersize=3, linewidth=0.9)
        for p in sequential:
            ax.annotate(str(p["steps"]), (p["seconds"], p[metric]), xytext=(1, -2),
                        textcoords="offset points", fontsize=8, color="#444444", va="top")
    for p in points:
        if p["series"] == "views":
            ax.plot(p["seconds"], p[metric], color="#222222", marker="x", markersize=6,
                    linestyle="none")
        elif p["series"] in SERIES:
            _, color, marker = SERIES[p["series"]]
            ax.plot(p["seconds"], p[metric], color=color, marker=marker, markersize=5.5,
                    markerfacecolor=color if p["gpus"] == 8 else "white", linestyle="none",
                    zorder=3)


def figure(out, data):
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8}):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.35), sharex="col")
        fig.subplots_adjust(left=0.078, right=0.99, bottom=0.235, top=0.94, wspace=0.2,
                            hspace=0.09)
        for column, scene in enumerate(targets.SCENES):
            entry = data.get(scene)
            axes[0, column].set_title(scene.capitalize())
            for row, metric in enumerate(("test_psnr_cc", "train_psnr")):
                ax = axes[row, column]
                if column == 0:
                    ax.set_ylabel(METRIC_LABELS[metric])
                if entry is None:
                    ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center",
                            va="center")
                    continue
                ax.axhline(entry["thresholds"][metric], color="#B2182B", linestyle="--",
                           linewidth=0.8)
                draw(ax, entry["points"], metric)
                ax.set_xscale("log")
                ax.margins(x=0.1, y=0.2)
                ax.grid(axis="y", linewidth=0.5, alpha=0.28)
        for column in range(len(targets.SCENES)):
            ax = axes[1, column]
            if ax.get_xscale() == "log":
                low, high = ax.get_xlim()
                ticks = [t for t in (1, 1.5, 2, 3, 5, 7, 10, 20, 30, 50) if low <= t <= high]
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                ax.xaxis.set_minor_formatter(NullFormatter())
        fig.text(0.53, 0.125, "Seconds per frame (log scale)", ha="center")
        handles = [Line2D([], [], color="#222222", marker="o", markersize=3, linewidth=0.9,
                          label="1 GPU, sequential (steps)"),
                   Line2D([], [], color="#222222", marker="x", linestyle="none", markersize=6,
                          label="1 GPU, several views"),
                   *(Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5.5,
                            label=label) for label, color, marker in SERIES.values()),
                   Line2D([], [], color="#555555", marker="s", markerfacecolor="white",
                          linestyle="none", markersize=5.5, label="hollow: 4 GPUs"),
                   Line2D([], [], color="#555555", marker="s", linestyle="none", markersize=5.5,
                          label="filled: 8 GPUs"),
                   Line2D([], [], color="#B2182B", linestyle="--", linewidth=0.8,
                          label=r"$Q-\delta$")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4,
                   frameon=False, columnspacing=1.2, handletextpad=0.4, labelspacing=0.25)
        save_figure(fig, out)


def generate(out, mgpu, g0):
    inputs = Inputs()
    summary = inputs.read(out / "figures/mgpu_summary.json")
    old = inputs.read(out / "figures/tab_main_rows.json")
    model = inputs.read(out / "figures/mgpu_cost_model.json")
    scenes = targets.analyse(inputs, mgpu, g0, summary)
    data = figure_data(scenes)
    for name, content in (("figures/targets.json", scenes), ("figures/fig_targets.json", data)):
        (out / name).write_text(json.dumps(content, indent=1, allow_nan=False) + "\n",
                                encoding="utf-8")
    figure(out / "figures/fig_targets.pdf", data)
    main_table(out / "tables/tab_targets.tex", scenes)
    compact_table(out / "tables/tab_targets_compact.tex", scenes)
    targets_main_table(out / "tables/tab_targets_main.tex", scenes)
    baseline_note(out / "tables/cap_targets_main.tex", scenes)
    caption(out / "tables/cap_targets.tex", scenes)
    body_table(out / "tables/tab_targets_body.tex", scenes)
    body_note(out / "tables/cap_targets_body.tex", scenes)
    settings_table(out / "tables/tab_tgt_settings.tex", scenes)
    direct_table(out / "tables/tab_direct.tex", scenes)
    direct_main_table(out / "tables/tab_direct_main.tex", scenes)
    delta_table(out / "tables/tab_delta.tex", scenes)
    transport_table(out / "tables/tab_transport.tex", scenes)
    transport_main_table(out / "tables/tab_transport_main.tex", scenes)
    view_table(out / "tables/tab_view_sensitivity.tex", scenes)
    seed_table(out / "tables/tab_seed_spread.tex", scenes)
    simulated_table(out / "tables/tab_tgt_simulated.tex", scenes)
    taogs_profile.write(out / "tables/taogs_macros.tex", taogs_profile.read_profile(inputs))
    setup_env.write(out / "tables/env_macros.tex", setup_env.read_env(inputs, mgpu))
    for scene, data in scenes.items():
        for target, found in data["direct"].items():
            for d in found:
                if not d["same_order"]:
                    print(f"Warning: raw and calibrated intervals of {scene}, target {target}, "
                          f"{d['gpus']} GPUs rank the splits differently")
    single_table(out / "tables/tab_tgt_single.tex", scenes)
    efficiency_table(out / "tables/tab_efficiency.tex", scenes)
    text.write(out / "tables/tgt_macros.tex", scenes, old.get("rows", []), model)
    manifest = {name: inputs.manifest_entry() for name in (
        "figures/targets.json", "figures/fig_targets.json", "figures/fig_targets.pdf",
        "tables/tab_targets.tex", "tables/tab_targets_compact.tex", "tables/cap_targets.tex", "tables/tab_tgt_settings.tex",
        "tables/tab_tgt_single.tex", "tables/tab_efficiency.tex", "tables/tgt_macros.tex",
        "tables/tab_direct.tex", "tables/tab_direct_main.tex", "tables/tab_targets_main.tex",
        "tables/cap_targets_main.tex", "tables/tab_targets_body.tex", "tables/cap_targets_body.tex",
        "tables/tab_delta.tex", "tables/tab_view_sensitivity.tex",
        "tables/tab_seed_spread.tex", "tables/tab_transport.tex", "tables/tab_transport_main.tex",
        "tables/tab_tgt_simulated.tex", "tables/taogs_macros.tex", "tables/env_macros.tex")}
    return manifest
