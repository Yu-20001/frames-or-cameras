"""Tables and in-text numbers for the paper, derived from saved results and the generated JSON."""

import json
from statistics import mean, median

import mgpu_figs as mg
import p0
import p0_text
from make_all import ROOT, Inputs, decimal, display_path, g0_run, table


SCENES = ("basketball", "juggle")
EPSILONS = ("0.00", "0.03", "0.05", "0.10")
MAIN_JOBS = (("T-p4", "Camera", 4), ("T-p8", "Camera", 8),
             ("C-w4-L125", "Frame", 4), ("C-w8-L62", "Frame", 8))
# Frames in flight x cameras per step -> schedule, for about 500 and about 250 images per frame.
ALLOCATIONS = (
    (r"$8\times1$", "wfcN500L62", "wfcN250L31"),
    (r"$4\times2$", "wfcN250L62b2", "wfcN124L31b2"),
    (r"$2\times4$", "wfcN124L62b4", "wfcN62L31b4"),
    (r"$1\times8$", "b8N62", "b8N31"),
)
# (video, budget index); index 1 selects the shorter schedule, released at step 31.
ALLOCATION_COLUMNS = (("basketball", 1), ("basketball", 0), ("juggle", 1), ("juggle", 0),
                      ("football", 0), ("tennis", 0))
# Camera-split timing settings that were run twice, and the training time (s) that marks a slow frame.
REPEAT_SCENE = "basketball"
REPEAT_GPUS = (1, 2, 4)
SLOW_FRAME_S = 1.5
FIXED_WORK = r"$^{\dagger}$"
EMULATED_QUALITY = r"$^{\ddagger}$"
SCORED_QUALITY = r"$^{\S}$"
METRIC_ROWS = (("interval", "Frame interval"), ("train", "Train speedup"),
               *((f"test_{eps}", rf"Test speedup, $\epsilon={eps}$") for eps in EPSILONS))
TEXT_RUNS = {
    "matched_step_extrapolation": {
        scene: ("wfN250L31", "wfcN250L31") for scene in SCENES
    },
    "regularizer_weight": {
        f"{schedule}{suffix}": (schedule, suffix)
        for suffix in ("_r0.25", "", "_r4")
        for schedule in ("seqn62", "wfcN500L62", "b8N62", "seqn500")
    },
}
# Timing runs quoted for per-frame costs, and the step count of a static-scene fit they are set against.
COST_JOBS = ("B-p8", "T-p8", "C-w8-L62")
STATIC_STEPS = 30_000
# TaoGS appearance runs on the high-motion segment, by appearance steps on the critical path:
# (steps, GPUs of the split, run per schedule). Frame splits train 10,000 steps and release at "steps";
# camera splits train "steps" steps with as many views as GPUs (the 625-step run also uses eight).
TAOGS_ROWS = (
    (10_000, 1, {"sequential": "base"}),
    (5000, 2, {"frame": "wfN10000L5000"}),
    (2500, 4, {"sequential": "app2500", "frame": "wfN10000L2500", "camera": "camB4N2500"}),
    (1250, 8, {"sequential": "app1250", "frame": "wfN10000L1250", "camera": "camB8N1250"}),
    (625, 8, {"sequential": "app625", "camera": "camB8N625"}),
)
TAOGS_SPLITS = ("sequential", "frame", "camera")
TAOGS_VIEWS = ("heldout", "train4")
TAOGS_LAST_FRAME = 29
# 3DGStream emulation on one GPU: (label, GPUs the split would use, run). Every split setting trains
# about the original 250 images per frame; the "Sequential" rows below the first train fewer steps.
GSTREAM_RUNS = (
    ("Sequential, original", 1, "orig"),
    ("Sequential", 1, "b1s050"),
    ("Camera split", 2, "b2s050"),
    ("Sequential", 1, "b1s025"),
    ("Camera split", 4, "b4s025"),
    ("Frame split", 4, "handoff_p4"),
    ("Camera split", 8, "b8s0125"),
    ("Frame split", 8, "handoff_p8"),
)
GSTREAM_UNMODIFIED = "baseline_50"
GSTREAM_LAST_FRAME = 49
GSTREAM_HALVES = (("all", 1, 49), ("first", 1, 24), ("second", 25, 49))
LONG_RUNS = ("seqn62", "wfcN500L62", "seqn500")
HALVES = (("first", 1, 74), ("second", 75, 149), ("all", 1, 149))


def means(inputs, path, first=1, last=49):
    """Mean test CC and train PSNR over an inclusive frame range; None if any frame is missing."""
    rows = [row for row in inputs.read(path).get("per_frame", []) if first <= row["frame"] <= last]
    if len(rows) != last - first + 1:
        return {metric: None for metric in mg.METRICS}
    return {metric: (sum(row[metric] for row in rows) / len(rows)
                     if all(row.get(metric) is not None for row in rows) else None)
            for metric in mg.METRICS}


def pair(values):
    test, train = values["test_psnr_cc"], values["train_psnr"]
    return "--" if test is None or train is None else f"{test:.2f}/{train:.2f}"


def main_rows(speedups):
    for scene in SCENES:
        for job, split, gpus in MAIN_JOBS:
            found = [r for r in speedups.get("rows", []) if r["scene"] == scene and r["job"] == job]
            if len(found) == 1:
                yield scene.capitalize(), split, gpus, found[0]


def fixed_work(row, gpus):
    """Which ratio cells divide by one GPU running the row's own view batch and step count.

    Returns one flag per test tolerance, then one for the train-matched ratio. Only camera-split
    rows can be fixed-work comparisons.
    """
    if not row["job"].startswith("T-p"):
        return [False] * (len(EPSILONS) + 1)
    flags = []
    for eps in EPSILONS:
        baseline = row["test"][eps]["baseline"]
        flags.append(bool(baseline) and baseline["kind"] == f"E-p1-v{gpus}")
    a, b = (row["train_f11"][key] for key in ("baseline_a_s", "baseline_b_s"))
    flags.append(a is not None and b is not None and b <= a)
    return flags


def ratio_values(row, kind):
    train_key = "speedup_mean_calibrated" if kind == "calibrated" else "speedup_mean_uncalibrated"
    return [*(row["test"][eps][f"speedup_{kind}"] for eps in EPSILONS), row["train_f11"][train_key]]


def single(value):
    return None if value is None else {"mean": value, "sd": None, "n": 1}


def main_entries(speedups, repeated):
    """Rows of the main table: repeated runs where they exist, otherwise the first timing run.

    Mixed splits only come from the repeated runs and follow the pure splits of their GPU count.
    """
    first = {(scene, split, gpus): row for scene, split, gpus, row in main_rows(speedups)}
    later = {(r["scene"], r["split"], r["gpus"]): r for r in repeated.get("rows", [])
             if r["gpus"] in (4, 8)}
    entries = []
    for scene in SCENES:
        keys = [(split, gpus) for _, split, gpus in MAIN_JOBS]
        keys += sorted(((split, gpus) for name, split, gpus in later
                        if name == scene and split.startswith("Mix")), key=lambda k: (k[1], k[0]))
        for split, gpus in keys:
            new = later.get((scene, split, gpus))
            old = first.get((scene.capitalize(), split, gpus))
            if new:
                fixed = [split == "Camera" and bool(new["test"][eps]["baseline"])
                         and new["test"][eps]["baseline"]["kind"] == f"E-p1-v{gpus}"
                         for eps in EPSILONS]
                fixed.append(new["train"]["fixed_work"] and split == "Camera")
                entry = {
                    "repeated": True, "test_cc": new["quality"]["test_psnr_cc"],
                    "train": new["quality"]["train_psnr"],
                    "emulated": new["quality"]["source"] == "emulated", "fixed_work": fixed,
                    "scored": new["quality"]["source"] == "scored",
                    "baselines": [(new["test"][eps]["baseline"] or {}).get("kind")
                                  for eps in EPSILONS],
                    "warmup_raw": new["warmup_raw_s"],
                    **{f"interval_{kind}": new["frame_s" if kind == "calibrated" else "raw_s"]
                       for kind in ("calibrated", "raw")},
                    **{f"ratios_{kind}": [*(new["test"][eps][kind] for eps in EPSILONS),
                                          new["train"][kind]]
                       for kind in ("calibrated", "raw")},
                }
            elif old:
                entry = {
                    "repeated": False, "test_cc": old["test_psnr_cc"], "train": old["train_psnr"],
                    "emulated": False, "fixed_work": fixed_work(old, gpus),
                    "scored": False, "warmup_raw": None,
                    "baselines": [(old["test"][eps]["baseline"] or {}).get("kind")
                                  for eps in EPSILONS],
                    **{f"interval_{kind}": single(old[f"frame_mean_s_{kind}"])
                       for kind in ("calibrated", "raw")},
                    **{f"ratios_{kind}": [single(v) for v in ratio_values(old, kind)]
                       for kind in ("calibrated", "raw")},
                }
            else:
                continue
            entries.append({"scene": scene.capitalize(), "split": split, "gpus": gpus, **entry})
    return entries


def spread_cell(value):
    if value is None or value["mean"] is None:
        return "--"
    if value["sd"] is None:
        return decimal(value["mean"])
    return rf"{value['mean']:.2f}{{\tiny$\pm${value['sd']:.2f}}}"


def split_cell(entry):
    marker = (EMULATED_QUALITY if entry["emulated"]
              else SCORED_QUALITY if entry["scored"] else "")
    return entry["split"] + marker


def runs_cell(entry):
    interval = entry["interval_calibrated"]
    return "--" if interval is None else str(interval["n"])


def main_table(out, entries):
    rows = [[e["scene"], split_cell(e), str(e["gpus"]), runs_cell(e), decimal(e["test_cc"]),
             decimal(e["train"]),
             spread_cell(e["interval_calibrated"]),
             *(spread_cell(value) + (FIXED_WORK if flag else "")
               for value, flag in zip(e["ratios_calibrated"], e["fixed_work"]))]
            for e in entries]
    headings = [["Scene", "Split", "GPUs", "$n$", "Test CC", "Train", "Interval",
                 r"\multicolumn{4}{c}{Test-matched, $\epsilon$ (dB)}",
                 "Train"],
                ["", "", "", "", "(dB)", "(dB)", "(s)", *EPSILONS, "matched"]]
    table(out, "@{}llrrrrrrrrrr@{}", headings, rows)


def main_caption(out, entries):
    """The sentences of the caption that depend on which runs fill the table."""
    repeated = [e for e in entries if e["repeated"]]
    if not repeated:
        text = ("Camera quality comes from the 50-frame runs of the same allocation and timing "
                "from 20 frames. Each row is one timing run.")
    else:
        text = (r"$n$: timing runs. Rows with $\pm$ report the mean and sample standard deviation "
                "of repeated runs on A100-80GB, without the first job of each launch, against "
                "A100-80GB single-GPU baselines (one-GPU view batches of four and eight only); "
                "the spread is in timing only.")
        if len(repeated) < len(entries):
            text += " Rows with $n=1$ are one run of the exploratory sweep, with its own baselines."
    if any(e["scored"] for e in entries):
        text += r" $^{\S}$: quality of the hardware run, scored offline."
    if any(e["emulated"] for e in entries):
        text += (r" $^{\ddagger}$: quality from single-GPU emulation of the matching schedule, "
                 "not from the timed hardware.")
    out.write_text(rf"\def\mainnote{{{text}}}" + "\n", encoding="utf-8")


def raw_table(out, entries):
    def warmup(entry):
        return "--" if entry["warmup_raw"] is None else decimal(entry["warmup_raw"]["mean"])

    rows = [[e["scene"], split_cell(e), str(e["gpus"]), runs_cell(e),
             spread_cell(e["interval_raw"]), warmup(e),
             *(spread_cell(value) for value in e["ratios_raw"])] for e in entries]
    headings = [["Scene", "Split", "$P$", "$n$", "s", "Warm-up",
                 r"\multicolumn{4}{c}{Test at $\epsilon$}", "Train"],
                ["", "", "", "", "", "(s)", *EPSILONS, ""]]
    table(out, "@{}llrrrrrrrrr@{}", headings, rows)


def quality_check_table(out, checks):
    """Hardware minus emulation quality of the mixed models, or an empty file without any."""
    if not checks:
        out.write_text("% no offline-scored mixed runs yet\n", encoding="utf-8")
        return
    body = out.with_suffix(".body")
    rows = [[c["scene"].capitalize(), rf"{c['groups']}$\times${c['cameras']}",
             rf"\texttt{{{c['schedule']}}}",
             *(cell for metric in ("test_psnr_cc", "train_psnr") for cell in (
                 f"{c[metric]['hardware']:.2f}", f"{c[metric]['emulated']:.2f}",
                 f"{c[metric]['mean_difference']:+.3f}",
                 f"{c[metric]['max_frame_difference']:.3f}"))] for c in checks]
    table(body, "@{}lllrrrrrrrr@{}",
          [["Scene", "Mix", "Emulation", r"\multicolumn{4}{c}{Test CC (dB)}",
            r"\multicolumn{4}{c}{Training PSNR (dB)}"],
           ["", "", "", *("HW", "Emu.", "Mean", "Max") * 2]], rows)
    text = body.read_text(encoding="utf-8")
    body.unlink()
    out.write_text(
        "\\begin{table}[!ht]\n\\centering\n\\caption{Hardware against emulation for the mixed "
        "splits, frames 1--49. \\emph{Mean} is the mean per-frame difference, hardware minus "
        "emulation; \\emph{Max} the largest absolute difference of a frame. The "
        "$4\\times2$ hardware run has 248 steps, its emulation 250.}\n"
        "\\label{tab:p0-quality}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n" + text
        + "\\end{table}\n", encoding="utf-8")


def step_time_table(out, summary):
    """Raw milliseconds per step of the camera split's timing runs, by GPU count."""
    rows = []
    for gpus in (1, 2, 4, 8):
        row = [str(gpus)]
        for scene in SCENES:
            entry = next((e for e in summary.get("scenes", {}).get(scene, {}).get("settings", [])
                          if e["job"] == f"T-p{gpus}"), None)
            value = entry and entry["stats"]["raw_ms_per_step"]
            row.append(decimal(value["mean"]) if value else "--")
        rows.append(row)
    table(out, "@{}rrr@{}", [["GPUs", *(s.capitalize() for s in SCENES)]], rows)


def reg_steps_table(out, summary):
    """Calibrated step time of the three regularizer placements, eager and compiled."""
    entries = summary.get("scenes", {}).get("basketball", {}).get("settings", [])
    jobs = {e["job"]: e for e in entries}
    rows = []
    for reg, label in (("replicate", "Replicate"), ("rank0", "Rank zero"), ("shard", "Shard")):
        row = [label]
        for gpus in (2, 4):
            for mode in ("eager", "compile"):
                entry = jobs.get(f"A-p{gpus}-{reg}-{mode}")
                value = entry and entry["stats"]["ms_per_step"]
                row.append(decimal(value["mean"]) if value else "--")
        rows.append(row)
    headings = [["", r"\multicolumn{2}{c}{2 GPUs}", r"\multicolumn{2}{c}{4 GPUs}"],
                ["Regularizer", "Eager", "Comp.", "Eager", "Comp."]]
    table(out, "@{}lrrrr@{}", headings, rows)


def reg_step_macros(out, summary):
    """Macros for the introduction's regularizer sentence: the four-GPU basketball step with the
    replicated eager regularizer and with the sharded compiled one (the corners of Table~\\ref{tab:reg-steps})."""
    jobs = {e["job"]: e for e in summary.get("scenes", {}).get("basketball", {}).get("settings", [])}
    lines = ["% Generated by scripts/paper_tables.py; sources in figures/mgpu_summary.json."]
    for name, job in (("regEagerReplicateFour", "A-p4-replicate-eager"),
                      ("regCompileShardFour", "A-p4-shard-compile")):
        value = jobs.get(job, {}).get("stats", {}).get("ms_per_step")
        lines.append(rf"\gdef\{name}{{{decimal(value['mean']) if value else '--'}}}%")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ablation_table(out, inputs, g0):
    """Single-GPU emulation ablations: test CC / training PSNR over frames 1-49."""
    groups = (
        (r"Extrapolation, $N{=}250$, $L{=}31$", (
            ("Step-62 snapshot of $t-2$", "wfN250L31", ""),
            ("Step-31 snapshot of $t-2$", "wfcN250L31", ""))),
        ("Adam, 8 views per step", (
            ("Default", "b8N62", ""), (r"Grendel-style", "b8N62e", ""),
            (r"gsplat-style", "b8N62g", ""))),
        (r"Regularizer weight $\times0.25$ / $\times4$", (
            (r"62 sequential, $\times0.25$", "seqn62", "_r0.25"),
            (r"62 sequential, $\times4$", "seqn62", "_r4"),
            (r"Handoff, $\times0.25$", "wfcN500L62", "_r0.25"),
            (r"Handoff, $\times4$", "wfcN500L62", "_r4"),
            (r"8 cameras, $\times0.25$", "b8N62", "_r0.25"),
            (r"8 cameras, $\times4$", "b8N62", "_r4"),
            (r"500 sequential, $\times0.25$", "seqn500", "_r0.25"),
            (r"500 sequential, $\times4$", "seqn500", "_r4"))),
        ("After handoff (tennis, first column)", (
            ("No correction", "wfcN500L62", ""), ("Full parameter shift", "wfccN500L62", ""),
            ("Damped shift", "wfccN500L62a0.28", ""), ("Reference only", "wfcrN500L62", ""))),
    )
    rows = []
    for index, (title, runs) in enumerate(groups):
        if index:
            rows.append([r"\midrule" + "\n" + rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{title}}}}}"])
        else:
            rows.append([rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{title}}}}}"])
        tennis = "tennis" in title
        for label, schedule, suffix in runs:
            scenes = ("tennis", None) if tennis else ("basketball", "juggle")
            cells = [label]
            for scene in scenes:
                path = g0_run(g0, scene, schedule, suffix) if scene else None
                cells.append(pair(means(inputs, path)) if path and path.is_file() else "--")
            rows.append(cells)
    table(out, "@{}lcc@{}", [["Variant", "Basketball", "Juggle"]], rows)


def profile_table(out, rows):
    """The per-rank profile table, or an empty file while no profile runs exist."""
    if not rows:
        out.write_text("% no eight-GPU profile runs yet\n", encoding="utf-8")
        return
    body = out.with_suffix(".body")
    cells = []
    for index, r in enumerate(rows):
        for rank in r["ranks"]:
            first = rank["rank"] == 0
            cell = [r["scene"].capitalize(), "yes" if r["prefetch"] else "no", str(r["n"]),
                    str(rank["rank"]),
                    *(decimal(rank[k]) for k in ("compute_ms", "image_fwd_ms", "reg_fwd_ms",
                                                 "backward_ms", "adam_ms", "transfer_ms",
                                                 "wait_ms")),
                    decimal(r["ms_per_step"]) if first else "",
                    decimal(r["load_s"]) if first else ""]
            if first and index:
                cell[0] = "\\midrule\n" + cell[0]
            cells.append(cell)
    table(body, "@{}llrrrrrrrrrrr@{}",
          [["Scene", "Prefetch", "$n$", "Rank", "Compute", "Image", "Reg.", "Back.", "Adam",
            "Transfer", "Wait", "Step", "Load"],
           ["", "", "", "", "(ms)", "fwd", "fwd", "", "", "(ms)", "(ms)", "(ms)", "(s)"]], cells)
    text = body.read_text(encoding="utf-8")
    body.unlink()
    out.write_text(
        "\\begin{table}[!ht]\n\\centering\n\\caption{Per-rank profiles of the camera split on "
        "A100-80GB, raw milliseconds per step, without the first job of the launch. "
        "\\emph{Compute} is every segment but the all-reduce, including gradient packing and "
        "unpacking. The collective is timed as one segment: \\emph{Transfer} estimates it by the "
        "shortest over ranks and \\emph{Wait} is a rank's excess over that. Every segment is "
        "synchronized, so steps are slower than in the timing runs. \\emph{Load} is per frame.}\n"
        "\\label{tab:p0-profile}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n" + text
        + "\\end{table}\n", encoding="utf-8")


def error_table(out, model):
    held = model.get("held_out_validation", {})
    rows = []
    for key, label in METRIC_ROWS:
        value = held.get(key, {})
        error = value.get("mean_absolute_relative_error")
        ranks = [count[key] for scene in model.get("scenes", {}).values()
                 for gpus, count in scene["ranking"].items() if gpus in ("4", "8")]
        rows.append([label, str(value.get("n", 0)),
                     "--" if error is None else rf"{100 * error:.1f}\%",
                     f"{sum(r['correct'] for r in ranks)}/{sum(r['n_pairs'] for r in ranks)}"])
    table(out, "@{}lrrr@{}", [["Quantity", "$n$", "Error", "Pairs"]], rows)


def config_name(row):
    if row["kind"] == "camera":
        return "Cam"
    if row["kind"] == "frame":
        eager = "e" if row["mode"] == "eager" else ""
        return f"Fr/{row['release']}{eager}"
    return rf"Mix {row['groups']}$\times${row['cameras']}/{row['release']}"


def best_table(out, model):
    """The predicted best configuration per GPU count, among those with a prediction."""
    rows = []
    for scene, data in model.get("scenes", {}).items():
        by_job = {row["job"]: row for row in data["rows"]}
        for gpus in ("2", "4", "8"):
            cells = [scene.capitalize(), gpus]
            for key in ("interval", "train", "test_0.03", "test_0.10"):
                best = []
                for job in data["winners"][gpus][key]:
                    row = by_job[job]
                    value = (row["frame_mean_s"] if key == "interval" else
                             row["train_speedup"] if key == "train" else
                             row["test"][key.removeprefix("test_")]["speedup_calibrated"])
                    unit = " s" if key == "interval" else r"$\times$"
                    best.append(f"{config_name(row)} ({value:.2f}{unit})")
                cells.append(", ".join(best) or "--")
            rows.append(cells)
    headings = [["Scene", "$P$", "Shortest interval", "Train speedup",
                 r"Test, $\epsilon=0.03$", r"Test, $\epsilon=0.10$"]]
    table(out, "@{}lrllll@{}", headings, rows)


def allocation_table(out, inputs, g0):
    """One row per video and release step, one column per F x B allocation."""
    rows = []
    for scene, budget in ALLOCATION_COLUMNS:
        rows.append([f"{scene.capitalize()}, {31 if budget else 62}",
                     *(pair(means(inputs, g0_run(g0, scene, schedules[budget])))
                       for _, *schedules in ALLOCATIONS)])
    headings = [["Video, $L$", *(label for label, *_ in ALLOCATIONS)]]
    table(out, "@{}lcccc@{}", headings, rows)


def repeat_runs(inputs, mgpu, summary):
    """Both timing runs of the repeated settings, against the first run's single-GPU baseline.

    The baseline and the scene's reference calibration come from the first runs only. For P > 1
    the baseline is the train-matched one (Equation 2); for one GPU it is the sequential one.
    """
    data = summary.get("scenes", {}).get(REPEAT_SCENE)
    if not data:
        return []
    reference = data["reference_calibration_ms_per_step"]
    rows = []
    for gpus in REPEAT_GPUS:
        entry = next((e for e in data["settings"] if e["job"] == f"T-p{gpus}"), None)
        repeats = sorted(path for path in mgpu.glob(f"modal_*/*-rep*/{REPEAT_SCENE}/dp_*_T-p{gpus}.json")
                         if not mg.is_p0_run(path.parents[1]))
        if entry is None or not repeats:
            continue
        first, = entry["measurements"]
        a, b = first["baseline_a_s"], first["baseline_b_s"]
        baseline = a if gpus == 1 else min(a, b)
        for number, path in enumerate([ROOT / first["path"], *repeats], 1):
            result = mg.complete(inputs, path)
            run = path.parent.parent
            by_run, _ = mg.load_calibrations(inputs, [run])
            calibration = median(c["ms_per_step"] for c in by_run[run, REPEAT_SCENE])
            timing = result["timing"]
            raw = timing["frame_interval_s"]
            # Frames 2 onward, the frames the mean interval covers.
            train = {r["frame"]: r["seconds"] for r in result["per_frame"] if r["frame"] >= 2}
            slow = sorted(frame for frame, seconds in train.items() if seconds > SLOW_FRAME_S)
            rows.append({
                "gpus": gpus, "run": number, "path": display_path(path),
                "frame_mean_s_raw": raw, "frame_median_s_raw": timing["frame_interval_median_s"],
                "calibration_ms_per_step": calibration, "reference_ms_per_step": reference,
                "baseline_s": baseline,
                "speedup_raw": mg.speedup(baseline, raw),
                "speedup_calibrated": mg.speedup(
                    baseline, mg.normalize_time(raw, calibration, reference)),
                "train_s_mean": mean(train.values()), "slow_frames": slow,
                "train_s_mean_other_frames": mean(
                    seconds for frame, seconds in train.items() if frame not in slow),
                "load_s": timing["load_s"],
            })
    return rows


def repeat_table(out, repeats):
    rows = [[str(r["gpus"]), str(r["run"]), f"{r['frame_mean_s_raw']:.3f}",
             f"{r['frame_median_s_raw']:.3f}", f"{r['calibration_ms_per_step']:.2f}",
             decimal(r["speedup_raw"]), decimal(r["speedup_calibrated"])] for r in repeats]
    headings = [["$P$", "Run", "Mean", "Median", "Calib.", "Raw", "Calib."],
                ["", "", "(s)", "(s)", "(ms/step)", "speedup", "speedup"]]
    table(out, "@{}rrrrrrr@{}", headings, rows)


def text_numbers(inputs, g0):
    result = {}
    result["matched_step_extrapolation"] = {
        scene: {name: {**means(inputs, g0_run(g0, scene, name)),
                       "path": display_path(g0_run(g0, scene, name))} for name in names}
        for scene, names in TEXT_RUNS["matched_step_extrapolation"].items()
    }
    result["regularizer_weight"] = {}
    for key, (schedule, suffix) in TEXT_RUNS["regularizer_weight"].items():
        path = g0_run(g0, "basketball", schedule, suffix)
        result["regularizer_weight"][key] = {**means(inputs, path), "path": display_path(path)}
    result["basketball_150_frames"] = {}
    for schedule in LONG_RUNS:
        path = g0 / "basketball" / f"{schedule}_150_cc.json"
        result["basketball_150_frames"][schedule] = {
            "path": display_path(path),
            **{name: {"frames": [first, last], **means(inputs, path, first, last)}
               for name, first, last in HALVES},
        }
    return result


def per_frame_contrast(inputs, g0, taogs, summary):
    """Numbers that separate per-frame training from a static-scene fit.

    Regularizer shares of one single-GPU step, the per-frame costs of the multi-GPU timing runs
    next to the time their steps take, and the single-camera steps a camera batch is worth.
    """
    result = {"regularizer_share": {}, "per_frame_costs": {}, "camera_steps": {}}
    shares = result["regularizer_share"]
    for scene in SCENES:
        path = g0 / scene / "profile_step.json"
        profile = inputs.read(path)
        if profile:
            parts = profile["segmented_ms"]
            shares[f"dynamic3dgs_{scene}"] = {
                "share": (parts["regularisers"] + parts["backward_regularisers"])
                / profile["segmented_total_ms"], "path": display_path(path)}
    for stage in ("appearance", "motion"):
        path = taogs / f"profile_step_{stage}.json"
        profile = inputs.read(path)
        if profile:
            shares[f"taogs_{stage}"] = {"share": profile["reg_share"], "path": display_path(path)}
    for scene, data in summary.get("scenes", {}).items():
        by_job = {entry["job"]: entry for entry in data["settings"]}
        for job in COST_JOBS:
            if job not in by_job:
                continue
            entry = by_job[job]
            first, = entry["measurements"]
            run = inputs.read(ROOT / first["path"])
            timing = run.get("timing")
            if not timing:
                continue
            row = {"path": first["path"], "steps": entry["steps"], "load_s": timing["load_s"],
                   "ms_per_step": timing["ms_per_step"],
                   "step_time_s": entry["steps"] * timing["ms_per_step"] / 1000,
                   "load_share_at_static_steps": timing["load_s"] / (
                       STATIC_STEPS * timing["ms_per_step"] / 1000)}
            if "handoff_ms" in timing:
                row["handoff_ms"] = timing["handoff_ms"]
                row["frame_interval_s"] = timing["frame_interval_s"]
            result["per_frame_costs"].setdefault(scene, {})[job] = row
        for gpus in (1, 2, 4, 8):
            entry = by_job.get(f"T-p{gpus}")
            if entry:
                stats = entry["stats"]
                result["camera_steps"].setdefault(scene, {})[str(gpus)] = {
                    "steps": entry["steps"],
                    "equivalent_steps": stats["equivalent_steps"]["mean"],
                    "raw_ms_per_step": stats["raw_ms_per_step"]["mean"]}
    return result


def taogs_splits(inputs, results):
    """TaoGS appearance quality of both splits and short sequential runs, by critical-path steps.

    Each value is the mean foreground PSNR over frames 1-29 (``row[split][views]``), with the mean
    full-image PSNR of the same frames (white background) under ``row[split]["full"][views]``;
    None where no evaluation was saved.
    """
    rows = []
    for steps, gpus, runs in TAOGS_ROWS:
        row = {"critical_path_steps": steps, "split_gpus": gpus}
        for split, run in runs.items():
            row[split] = {"run": run, "full": {}}
            for views in TAOGS_VIEWS:
                path = results / f"{run}_{views}.json"
                frames = [f for f in inputs.read(path).get("per_frame", [])
                          if 1 <= f["frame"] <= TAOGS_LAST_FRAME]
                complete = len(frames) == TAOGS_LAST_FRAME
                row[split][views] = mean(f["psnr_fg"] for f in frames) if complete else None
                row[split]["full"][views] = mean(f["psnr"] for f in frames) if complete else None
        rows.append(row)
    return rows


def taogs_splits_table(out, splits):
    """Two blocks of the same rows: foreground PSNR, then full-image PSNR, held-out / training."""
    def cell(entry, full):
        if entry is None:
            return "---"
        values = entry["full"] if full else entry
        return " / ".join("---" if values[v] is None else decimal(values[v]) for v in TAOGS_VIEWS)

    rows = []
    for full, title in ((False, "Foreground PSNR"), (True, "Full-image PSNR")):
        rows.append([("\\midrule\n" if full else "") + rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}}"])
        rows += [[f"{r['critical_path_steps']:,}", str(r["split_gpus"]),
                  *(cell(r.get(split), full) for split in TAOGS_SPLITS)] for r in splits]
    headings = [["Steps", "$P$", "Sequential", "Frame split", "Camera split"]]
    table(out, "@{}rrccc@{}", headings, rows)


# PSNR the TaoGS paper reports in its Table 1 (jiang2025taogs), on its own data and evaluation.
TAOGS_PUBLISHED_PSNR = "37.26"
TAOGS_FULL_RUNS = ("base_heldout", "base_train4")


def taogs_fidelity(inputs, low_motion, high_motion):
    """Full-image PSNR (mean after the first frame) of the full-length sequential fit, both segments.

    The lowest and highest saved value over the held-out and the training cameras of each
    segment's 10,000-step run; None if no such evaluation was saved.
    """
    values = []
    for root in (low_motion, high_motion):
        for name in TAOGS_FULL_RUNS:
            saved = inputs.read(root / f"{name}.json").get("mean_after_first", {})
            if saved.get("psnr") is not None:
                values.append(float(saved["psnr"]))
    return {"low": min(values), "high": max(values), "n": len(values)} if values else None


def taogs_fidelity_macros(out, found):
    """Macros of the appendix sentence on the published TaoGS quality."""
    lines = ["% Generated by scripts/paper_tables.py (taogs_fidelity); sources in experiments/taogs/results*."]
    lines.append(rf"\gdef\TaogsPublishedPsnr{{{TAOGS_PUBLISHED_PSNR}}}%")
    low, high = ("--", "--") if found is None else (f"{found['low']:.1f}", f"{found['high']:.1f}")
    lines.append(rf"\gdef\TaogsFullLow{{{low}}}%")
    lines.append(rf"\gdef\TaogsFullHigh{{{high}}}%")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def gstream_run(inputs, path):
    """Means of one 3DGStream run over frames 1-49 (frame 0 is the untrained initial model).

    PSNR is of the full image from the one test camera, after the last stage. Training seconds and
    added Gaussians are None for the unmodified driver, which does not record them in this form.
    """
    saved = inputs.read(path)
    frames = {f["frame"]: f for f in saved.get("frames", [])}
    if sorted(frames) != list(range(1, GSTREAM_LAST_FRAME + 1)):
        return None

    def average(key, first=1, last=GSTREAM_LAST_FRAME):
        return mean(frames[t][key] for t in range(first, last + 1))

    result = {"path": display_path(path),
              "psnr": {name: average("psnr", first, last) for name, first, last in GSTREAM_HALVES},
              "train_s": None, "points_added": None}
    if "train_s1_s" in frames[1]:
        result["train_s"] = average("train_s1_s") + average("train_s2_s")
        result["points_added"] = average("points_added")
        stages = [saved["iterations_s1"], saved["iterations_s2"]]
        handoff = saved["handoff"]
        result["views_per_step"] = saved["b"]
        result["steps_per_frame"] = sum(stages)
        result["critical_path_steps"] = sum(stages) if handoff is None else handoff
        result["images_per_frame"] = saved["images_per_frame"]
    return result


def gstream_quality(inputs, results):
    """Every emulated 3DGStream setting, its gap to the original setting, and the unmodified code."""
    runs = {run: gstream_run(inputs, results / f"{run}.json") for _, _, run in GSTREAM_RUNS}
    original = runs["orig"]
    rows = []
    for label, gpus, run in GSTREAM_RUNS:
        entry = runs[run]
        if entry is None:
            continue
        delta = None if original is None else {
            name: entry["psnr"][name] - original["psnr"][name] for name, _, _ in GSTREAM_HALVES}
        rows.append({"setting": label, "split_gpus": gpus, "run": run, "delta": delta, **entry})
    return {"rows": rows,
            "unmodified": gstream_run(inputs, results / f"{GSTREAM_UNMODIFIED}.json")}


def gstream_table(out, quality):
    rows = []
    for r in quality["rows"]:
        delta = r["delta"] or {}
        rows.append([r["setting"], str(r["split_gpus"]), str(r["critical_path_steps"]),
                     str(r["images_per_frame"]), decimal(r["psnr"]["all"]),
                     *(decimal(delta.get(name), signed=True) for name, _, _ in GSTREAM_HALVES),
                     f"{r['points_added']:,.0f}", f"{r['train_s']:.2f}"])
    headings = [["Setting", "$P$", "Path", "Images", "PSNR",
                 r"\multicolumn{3}{c}{$\Delta$ to original (dB)}", "Added", "Train"],
                ["", "", "steps", "per frame", "(dB)", "1--49", "1--24", "25--49",
                 "Gaussians", "(s/frame)"]]
    table(out, "@{}lrrrrrrrrr@{}", headings, rows)


def step_shares(inputs, g0, taogs, gstream):
    """Camera-independent share of a profiled single-GPU step in the three pipelines.

    "loss" is the camera-independent loss alone (forward and backward); "all" adds the other work
    that does not depend on the camera. TaoGS was profiled by removing the loss, which gives no
    total, so its "all" is None.
    """
    rows = []
    for scene in SCENES:
        path = g0 / scene / "profile_step.json"
        profile = inputs.read(path)
        if profile:
            parts, total = profile["segmented_ms"], profile["segmented_total_ms"]
            loss = parts["regularisers"] + parts["backward_regularisers"]
            rows.append({"pipeline": "Dynamic 3D Gaussians", "case": scene.capitalize(),
                         "loss": loss / total, "all": (loss + parts["adam"]) / total,
                         "path": display_path(path)})
    for stage in ("appearance", "motion"):
        path = taogs / f"profile_step_{stage}.json"
        profile = inputs.read(path)
        if profile:
            rows.append({"pipeline": "TaoGS", "case": f"{stage.capitalize()} stage",
                         "loss": profile["reg_share"], "all": None, "path": display_path(path)})
    path = gstream / "profile_step.json"
    profile = inputs.read(path)
    if profile:
        for key, case in (("stage1", "Stage 1"), ("stage2", "Stage 2"),
                          ("frame_weighted", "Frame, step-weighted")):
            part = profile[key]
            rows.append({"pipeline": "3DGStream", "case": case, "loss": part["reg_share"],
                         "all": part["camera_independent_share"], "path": display_path(path)})
    return rows


def step_shares_table(out, shares):
    def percent(value):
        return "---" if value is None else rf"{100 * value:.1f}\%"

    rows = [[r["pipeline"], r["case"], percent(r["loss"]), percent(r["all"])] for r in shares]
    headings = [["Pipeline", "Profile", "Loss", "All work"]]
    table(out, "@{}llrr@{}", headings, rows)


def generate(out, g0, mgpu, taogs=ROOT / "experiments/taogs/results",
             gstream=ROOT / "experiments/gstream/results"):
    sources = {name: out / "figures" / f"{name}.json"
               for name in ("tab_mgpu_test_speedup", "mgpu_cost_model")}
    manifest, data = {}, {}
    for name, path in sources.items():
        inputs = Inputs()
        data[name] = inputs.read(path)
        manifest[name] = inputs.manifest_entry()

    def emit(output, writer, source):
        writer(out / output, data[source])
        manifest[output] = manifest[source]

    speed, model = "tab_mgpu_test_speedup", "mgpu_cost_model"
    inputs = Inputs()
    summary = inputs.read(out / "figures/mgpu_summary.json")
    repeated = p0.analyse(inputs, mgpu, g0, summary)
    profiles = p0.profile_rows(inputs, mgpu)
    entries = main_entries(data[speed], repeated)
    main_sources = inputs.manifest_entry()
    main_sources = {key: sorted(set(main_sources[key]) | set(manifest[speed][key]))
                    for key in main_sources}
    (out / "figures/tab_main_rows.json").write_text(
        json.dumps({"rows": entries, "repeated": repeated, "profiles": profiles},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    main_table(out / "tables/tab_main_speedup.tex", entries)
    main_caption(out / "tables/cap_main_speedup.tex", entries)
    raw_table(out / "tables/tab_main_speedup_raw.tex", entries)
    profile_table(out / "tables/tab_p0_profile.tex", profiles)
    quality_check_table(out / "tables/tab_p0_quality.tex", repeated["hardware_check"])
    p0_text.write(out / "tables/p0_macros.tex", entries, repeated, profiles)
    step_time_table(out / "tables/tab_step_time.tex", summary)
    reg_steps_table(out / "tables/tab_reg_steps.tex", summary)
    reg_step_macros(out / "tables/reg_macros.tex", summary)
    for output in ("figures/tab_main_rows.json", "tables/tab_main_speedup.tex",
                   "tables/cap_main_speedup.tex", "tables/tab_main_speedup_raw.tex",
                   "tables/tab_p0_profile.tex", "tables/tab_p0_quality.tex",
                   "tables/p0_macros.tex", "tables/tab_step_time.tex",
                   "tables/tab_reg_steps.tex", "tables/reg_macros.tex"):
        manifest[output] = main_sources
    inputs = Inputs()
    ablation_table(out / "tables/tab_ablations.tex", inputs, g0)
    manifest["tables/tab_ablations.tex"] = inputs.manifest_entry()
    emit("tables/tab_model_error.tex", error_table, model)
    emit("tables/tab_model_best.tex", best_table, model)

    inputs = Inputs()
    allocation_table(out / "tables/tab_allocation.tex", inputs, g0)
    manifest["tables/tab_allocation.tex"] = inputs.manifest_entry()
    inputs = Inputs()
    numbers = text_numbers(inputs, g0)
    summary = inputs.read(out / "figures/mgpu_summary.json")
    numbers["per_frame_contrast"] = per_frame_contrast(inputs, g0, taogs, summary)
    splits_inputs = Inputs()
    splits = taogs_splits(splits_inputs, taogs.with_name(taogs.name + "_160"))
    taogs_splits_table(out / "tables/tab_taogs_splits.tex", splits)
    manifest["tables/tab_taogs_splits.tex"] = splits_inputs.manifest_entry()
    numbers["taogs_high_motion_splits"] = splits
    fidelity = taogs_fidelity(splits_inputs, taogs, taogs.with_name(taogs.name + "_160"))
    taogs_fidelity_macros(out / "tables/taogs_quality_macros.tex", fidelity)
    manifest["tables/taogs_quality_macros.tex"] = splits_inputs.manifest_entry()
    numbers["taogs_full_image_psnr"] = fidelity
    inputs.used.update(splits_inputs.used)
    inputs.missing.update(splits_inputs.missing)
    gstream_inputs = Inputs()
    quality = gstream_quality(gstream_inputs, gstream)
    gstream_table(out / "tables/tab_gstream.tex", quality)
    manifest["tables/tab_gstream.tex"] = gstream_inputs.manifest_entry()
    numbers["gstream_quality"] = quality
    shares_inputs = Inputs()
    shares = step_shares(shares_inputs, g0, taogs, gstream)
    step_shares_table(out / "tables/tab_step_shares.tex", shares)
    manifest["tables/tab_step_shares.tex"] = shares_inputs.manifest_entry()
    numbers["camera_independent_shares"] = shares
    for extra in (gstream_inputs, shares_inputs):
        inputs.used.update(extra.used)
        inputs.missing.update(extra.missing)
    (out / "figures/paper_numbers.json").write_text(
        json.dumps(numbers, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest["figures/paper_numbers.json"] = inputs.manifest_entry()
    inputs = Inputs()
    summary = inputs.read(out / "figures/mgpu_summary.json")
    repeats = repeat_runs(inputs, mgpu, summary)
    (out / "figures/tab_repeats.json").write_text(
        json.dumps(repeats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    repeat_table(out / "tables/tab_repeats.tex", repeats)
    for output in ("figures/tab_repeats.json", "tables/tab_repeats.tex"):
        manifest[output] = inputs.manifest_entry()
    for name in sources:
        del manifest[name]
    return manifest
