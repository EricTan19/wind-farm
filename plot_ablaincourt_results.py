"""Plot the completed Ablaincourt FLORIS runs and the available FAST.Farm runs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from run_wfcrl_reward_fastfarm import make_tasks, paired_differences
from train_wfcrl_reward_experiment import summarize

ROOT = Path(__file__).resolve().parent / "results/ablaincourt"
FLORIS = "wfcrl_reward_experiment_45min_floris"
FASTFARM = "wfcrl_reward_experiment_45min_fastfarm"
SHARED = "shared_reward"
DIFFERENCE = "difference_reward"
CONTROLLERS = {
    SHARED: ("Shared-reward IPPO", "#206293"),
    DIFFERENCE: ("Difference-reward IPPO", "#bd561f"),
    "greedy_alignment": ("Greedy alignment", "#737c8b"),
    "floris_lookup": ("Static FLORIS lookup", "#138271"),
}
WINDS = {
    "constant_8ms_270": "Fixed at 270°",
    "crosses_270": "Crosses 270°",
    "above_270": "Above 270°",
    "below_270": "Below 270°",
}
HELD_OUT = tuple(WINDS)[1:]
INK = "#14283b"
MUTED = "#4d6274"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(run):
    return run["training"], run["wind"], run["arm"], run["seed"]


def fastfarm_snapshot(output):
    live = output / "fastfarm_comparison.json"
    archive = output.parent / "figures" / "fastfarm_snapshot.json"
    report = read(live if live.is_file() else archive)
    rows = {key(run): run for run in report["runs"]}
    # The coordinator can still be waiting on earlier cases in its queue.
    for path in (output / ".delegated-results").rglob("summary.json"):
        run = read(path)
        if run["status"] == "completed":
            case = key(run)
            if rows.setdefault(case, run) != run:
                raise ValueError(f"Conflicting completed results for {case}")
    planned = make_tasks(read(output / "protocol.json"), ("constant", "transfer", "changing"))
    if len(planned) != report["planned_rollouts"] or rows.keys() - set(planned):
        raise ValueError("FAST.Farm report and protocol describe different case lists")
    return rows, planned


def matched(rows, training, wind):
    runs = {arm: {seed: run for (regime, case, controller, seed), run in rows.items()
                  if (regime, case, controller) == (training, wind, arm)} for arm in CONTROLLERS}
    seeds = sorted(runs[SHARED].keys() & runs[DIFFERENCE].keys())
    for arm in (SHARED, DIFFERENCE):
        runs[arm] = {seed: runs[arm][seed] for seed in seeds}
    return runs, seeds


def save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=240, facecolor="white")
    plt.close(fig)


def plot_changing(rows, output, name, simulator, planned, yaw_label):
    fig, axes = plt.subplots(2, 1, figsize=(11.1, 7.8), sharex=True)
    fig.subplots_adjust(left=.105, right=.97, top=.79, bottom=.15, hspace=.24)
    fig.text(.105, .94, f"Ablaincourt | Changing-wind controllers in {simulator}",
             fontsize=21, weight="bold", color=INK)
    fig.text(.105, .889, f"Seven turbines · 45 scored minutes · {len(rows)}/{planned} scheduled rollouts available",
             fontsize=11, color=MUTED)
    handles = [Patch(facecolor=color, label=label) for label, color in CONTROLLERS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.097, .858),
               ncols=4, frameon=False, fontsize=10, columnspacing=1.3)
    metrics = (("energy_kwh", 1000, "Farm energy (MWh)", ".2f"),
               ("yaw_travel_deg", 1, yaw_label, ".0f"))
    data = []
    tick_labels = []
    for column, wind in enumerate(HELD_OUT):
        groups, seeds = matched(rows, "changing", wind)
        tick_labels.append(f"{WINDS[wind]}\n{len(seeds)} matched IPPO {'seed' if len(seeds) == 1 else 'seeds'}")
        for index, (arm, (_, color)) in enumerate(CONTROLLERS.items()):
            runs = list(groups[arm].values())
            position = column + (index - 1.5) * .20
            record = {"simulator": simulator, "wind": wind, "arm": arm, "runs": len(runs)}
            for ax, (metric, scale, _, fmt) in zip(axes, metrics):
                record[metric] = mean(r[metric] for r in runs) if runs else None
                if runs:
                    values = [run[metric] / scale for run in runs]
                    center = mean(values)
                    ax.bar(position, center, .17, color=color, alpha=.9, zorder=3)
                    ax.scatter(np.full(len(values), position), values, s=16,
                               color=INK, edgecolor="white", linewidth=.5, zorder=4)
                    ax.annotate(f"{center:{fmt}}", (position, max(center, *values)),
                                xytext=(0, 6), textcoords="offset points", ha="center",
                                fontsize=9, color=INK)
                else:
                    ax.text(position, .018, "—", transform=ax.get_xaxis_transform(),
                            ha="center", color=MUTED, fontsize=13)
            data.append(record)
    for ax, (_, _, label, _) in zip(axes, metrics):
        ax.set_ylabel(label)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.grid(axis="y", color="#dbe4eb", linewidth=.8)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(range(len(HELD_OUT)), tick_labels)
    axes[-1].set_xlim(-.55, len(HELD_OUT) - .45)
    note = ("— indicates an unavailable result." if len(rows) < planned
            else "Greedy alignment commands zero yaw offset in FLORIS.")
    fig.text(.105, .065, f"Bars are means. Dots are individual runs. {note}", fontsize=10, color=MUTED)
    save(fig, output, name)
    return data


def plot_paired(rows, output, planned):
    by_group = defaultdict(list)
    order = [("constant", wind) for wind in WINDS] + [("changing", wind) for wind in HELD_OUT]
    for training, wind in order:
        groups, seeds = matched(rows, training, wind)
        for seed in seeds:
            shared, difference = (groups[arm][seed] for arm in (SHARED, DIFFERENCE))
            by_group[training, wind].append({
                "training": training, "wind": wind, "seed": seed,
                "energy_change_pct": 100 * (difference["energy_kwh"] / shared["energy_kwh"] - 1),
                "yaw_change_deg": difference["yaw_travel_deg"] - shared["yaw_travel_deg"],
            })
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 6.5), sharey=True)
    fig.subplots_adjust(left=.31, right=.97, top=.77, bottom=.20, wspace=.22)
    fig.text(.062, .94, "Ablaincourt | Effect of the difference reward in FAST.Farm",
             fontsize=20, weight="bold", color=INK)
    fig.text(.062, .889, f"Difference-reward minus shared-reward IPPO · {len(rows)}/{planned} rollouts available",
             fontsize=11, color=MUTED)
    labels = []
    for y, (training, wind) in enumerate(order):
        group = by_group[training, wind]
        regime = "Fixed" if training == "constant" else "Changing"
        labels.append(f"{regime} training · {WINDS[wind]}  ({len(group)})")
        color = "#206293" if training == "constant" else "#bd561f"
        for ax, metric in zip(axes, ("energy_change_pct", "yaw_change_deg")):
            values = [row[metric] for row in group]
            if values:
                ax.hlines(y, min(values), max(values), color=color, alpha=.4, linewidth=2)
                ax.scatter(values, np.full(len(values), y), s=29, color=color, alpha=.55, zorder=3)
                ax.scatter(mean(values), y, s=70, marker="D", color=color, edgecolor="white", zorder=4)
    for ax, label in zip(axes, ("Energy change relative to shared (%)", "Measured yaw travel change (°)")):
        ax.set_xlabel(label)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1)
        ax.axhline(3.5, color="#dbe4eb", linewidth=1)
        ax.grid(axis="x", color="#dbe4eb", linewidth=.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)), labels)
    axes[0].set_ylim(len(order)-.5, -.5)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=MUTED, label="Matched seed"),
        Line2D([], [], marker="D", linestyle="", color=INK, label="Mean"),
    ], loc="lower left", bbox_to_anchor=(.052, .048), ncols=2, frameon=False, fontsize=10)
    fig.text(.40, .075, "Positive yaw change means more movement. Counts show matched pairs.",
             fontsize=10, color=MUTED)
    save(fig, output, "fastfarm_paired_reward_effect")
    return [row for group in by_group.values() for row in group]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": "#bccbd6", "pdf.fonttype": 42})
    native, cases = fastfarm_snapshot(args.root / FASTFARM)
    planned = len(cases)
    floris_report = read(args.root / FLORIS / "floris_comparison.json")
    floris = {key(run): run for run in floris_report["runs"]}
    comparison = plot_changing(native, args.output, "fastfarm_changing_wind", "FAST.Farm",
                               planned, "Measured yaw travel (°)")
    comparison += plot_changing(floris, args.output, "floris_changing_wind", "FLORIS",
                                floris_report["planned_rollouts"], "Yaw-target travel (°)")
    paired = plot_paired(native, args.output, planned)
    write_csv(args.output / "changing_wind_figure_data.csv", comparison)
    write_csv(args.output / "fastfarm_paired_figure_data.csv", paired)
    runs = [native[case] for case in cases if case in native]
    missing = [case for case in cases if case not in native]
    snapshot = {
        "status": "partial" if missing else "completed",
        "completed_rollouts": len(runs), "planned_rollouts": planned, "missing_cases": missing,
        "comparisons": summarize(runs), "paired_differences": paired_differences(runs),
        "runs": runs,
    }
    (args.output / "fastfarm_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Figures use {len(native)}/{planned} FAST.Farm and {len(floris)} FLORIS rollouts.")


if __name__ == "__main__":
    main()
