import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
IPPO_DIR = ROOT / "results" / "wfcrl_reward_experiment_45min"
MAPPO_DIR = ROOT / "results" / "wfcrl_mappo_experiment_45min"
DEFAULT_OUT = ROOT / "results" / "poster_figures"

CONTROLLERS = [
    ("greedy_alignment", "Greedy Alignment", "#7f8c8d", "//", True),
    ("floris_lookup", "Static FLORIS Lookup", "#2c3e50", "..", True),
    ("ippo_shared", "IPPO Shared", "#5dade2", "", False),
    ("ippo_difference", "IPPO Difference (CF)", "#1f618d", "", False),
    ("mappo_shared", "MAPPO Shared", "#f5b041", "", False),
    ("mappo_difference", "MAPPO Difference (CF)", "#b9770e", "", False),
]

# Hardcoded baselines for (training="constant", inflow="constant") missing from JSON
# Calculated from the same 45-min evaluation episodes used for the other runs.
CONST_TO_CONST_BASELINES = {
    "floris_lookup": {
        "arm": "floris_lookup",
        "training": "constant",
        "inflow": "constant",
        "energy_kwh": 2343.491125308579,
        "mean_farm_power_mw": 3.124654833744772,
        "yaw_travel_deg": 79.75602824431928,
        "energy_gain_vs_greedy_pct": 11.80430057631321,
    },
    "greedy_alignment": {
        "arm": "greedy_alignment",
        "training": "constant",
        "inflow": "constant",
        "energy_kwh": 2096.0652794469243,
        "mean_farm_power_mw": 2.7947537059292324,
        "yaw_travel_deg": 8.878552453199525,
        "energy_gain_vs_greedy_pct": 0.0,
    },
}


def load_runs(path):
    return json.loads(Path(path).read_text())["runs"]


def collect_records(ippo_runs, mappo_runs, include_const_baselines=True):
    """Map (training, inflow, controller_key) -> list of run dicts."""
    records = defaultdict(list)
    for r in ippo_runs:
        arm = r["arm"]
        key = arm if arm in ("greedy_alignment", "floris_lookup") else f"ippo_{arm.replace('_reward', '')}"
        records[(r["training"], r["inflow"], key)].append(r)
    for r in mappo_runs:
        arm = r["arm"]
        if arm in ("greedy_alignment", "floris_lookup"):
            continue
        key = f"mappo_{arm.replace('_reward', '')}"
        records[(r["training"], r["inflow"], key)].append(r)

    if include_const_baselines:
        for key, baseline_run in CONST_TO_CONST_BASELINES.items():
            if not records[("constant", "constant", key)]:
                records[("constant", "constant", key)].append(dict(baseline_run))

    return records


def summarize(runs, metric):
    """Return (mean, seed_std, n_seeds) by averaging over winds per seed first."""
    if not runs:
        return None
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[r.get("seed", "det")].append(r[metric])
    seed_means = [float(np.mean(vals)) for vals in by_seed.values()]
    mean = float(np.mean(seed_means))
    std = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
    return mean, std, len(seed_means)


def plot_simulator(cohorts, records, yaw_label, out_path, show_baselines_in_const_to_changing=True):
    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    n_cohorts = len(cohorts)
    # Adjust figure width, group spacing, and bar width dynamically so 2-cohort plots don't have a wide gap
    if n_cohorts == 2:
        fig_w = 10.5
        bar_width = 0.13
        group_spacing = 0.95
    else:
        fig_w = 13.8
        bar_width = 0.13
        group_spacing = 1.15

    fig, axes = plt.subplots(
        2, 1, figsize=(fig_w, 8.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    metrics = [
        ("energy_kwh", "Mean Farm Energy (kWh)", "{:.0f}"),
        ("yaw_travel_deg", yaw_label, "{:.1f}°"),
    ]

    group_centers = np.arange(n_cohorts) * group_spacing

    for ax, (metric, ylabel, fmt) in zip(axes, metrics):
        for g_idx, (training, inflow, cohort_label) in enumerate(cohorts):
            present = []
            for key, label, color, hatch, is_det in CONTROLLERS:
                runs = records.get((training, inflow, key), [])
                if not runs and is_det and show_baselines_in_const_to_changing and inflow == "changing":
                    runs = records.get(("changing", "changing", key), [])
                if runs:
                    present.append((key, label, color, hatch, is_det, summarize(runs, metric)))

            n_bars = len(present)
            offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bar_width
            for offset, (key, label, color, hatch, is_det, (mean, std, n_seeds)) in zip(offsets, present):
                x = group_centers[g_idx] + offset
                err = std if not is_det else None
                ax.bar(
                    x, mean, width=bar_width * 0.90,
                    yerr=err, capsize=4.0, error_kw={"elinewidth": 1.4, "ecolor": "#222222"},
                    color=color, hatch=hatch, edgecolor="#222222", linewidth=0.8,
                    label=label if g_idx == 0 and ax is axes[0] else None,
                    zorder=3,
                )

        ax.set_ylabel(ylabel, fontsize=14, fontweight="bold")
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        _, ymax = ax.get_ylim()
        ax.set_ylim(0, ymax * 1.18)

    # Add value labels using finalized ylims so text offsets are uniform
    for ax, (metric, ylabel, fmt) in zip(axes, metrics):
        ymax = ax.get_ylim()[1]
        for g_idx, (training, inflow, _) in enumerate(cohorts):
            present = []
            for key, label, color, hatch, is_det in CONTROLLERS:
                runs = records.get((training, inflow, key), [])
                if not runs and is_det and show_baselines_in_const_to_changing and inflow == "changing":
                    runs = records.get(("changing", "changing", key), [])
                if runs:
                    present.append((is_det, summarize(runs, metric)))
            n_bars = len(present)
            offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bar_width
            for offset, (is_det, (mean, std, _)) in zip(offsets, present):
                x = group_centers[g_idx] + offset
                top = mean + (std if not is_det else 0.0)
                ax.text(
                    x, top + ymax * 0.015, fmt.format(mean),
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#1a1a1a",
                )

    axes[-1].set_xticks(group_centers)
    axes[-1].set_xticklabels([c[2] for c in cohorts], fontsize=13.5, fontweight="bold")
    axes[-1].set_xlim(
        group_centers[0] - group_spacing * 0.55,
        group_centers[-1] + group_spacing * 0.55,
    )

    # Deduplicate legend in desired order and place cleanly at the top
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ordered_labels = [lbl for _, lbl, _, _, _ in CONTROLLERS if lbl in by_label]
    legend_cols = 3
    top_rect = 0.87

    fig.legend(
        [by_label[lbl] for lbl in ordered_labels], ordered_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=legend_cols, frameon=True, framealpha=0.95, fontsize=12.5,
    )

    fig.tight_layout(rect=[0, 0.01, 1, top_rect])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_summary(name, cohorts, records):
    print(f"\n=== {name} ===")
    for training, inflow, label in cohorts:
        clean_label = label.replace("\n", " ")
        print(f"  [{clean_label}]")
        for key, cname, _, _, is_det in CONTROLLERS:
            runs = records.get((training, inflow, key), [])
            if not runs and is_det and inflow == "changing":
                runs = records.get(("changing", "changing", key), [])
            if not runs:
                continue
            em, es, n = summarize(runs, "energy_kwh")
            ym, ys, _ = summarize(runs, "yaw_travel_deg")
            tag = f"n={n} winds (det.)" if is_det else f"n={n} seeds"
            print(f"    {cname:<24} | Energy: {em:7.1f} ± {es:5.1f} kWh | Yaw: {ym:5.1f} ± {ys:4.1f}° ({tag})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    ff_records = collect_records(
        load_runs(IPPO_DIR / "fastfarm_comparison.json"),
        load_runs(MAPPO_DIR / "fastfarm_comparison.json"),
        include_const_baselines=True,
    )
    floris_records = collect_records(
        load_runs(IPPO_DIR / "floris_comparison.json"),
        load_runs(MAPPO_DIR / "floris_comparison.json"),
        include_const_baselines=True,
    )

    ff_cohorts = [
        ("constant", "constant", "Train: Constant → Test: Constant\n(5 seeds)"),
        ("constant", "changing", "Train: Constant → Test: Changing\n(5 seeds; 3 held-out winds)"),
        ("changing", "changing", "Train: Changing → Test: Changing\n(3 seeds; 3 held-out winds)"),
    ]
    floris_cohorts = [
        ("constant", "constant", "Train: Constant → Test: Constant\n(5 seeds)"),
        ("changing", "changing", "Train: Changing → Test: Changing\n(3 seeds; 3 held-out winds)"),
    ]

    print_summary("FAST.Farm (45 min dynamic)", ff_cohorts, ff_records)
    print_summary("FLORIS (45 min steady-state)", floris_cohorts, floris_records)
    print()

    plot_simulator(
        ff_cohorts, ff_records,
        "Mean Measured Yaw Travel (deg)",
        args.output / "fastfarm_grouped_bars.png",
    )
    plot_simulator(
        floris_cohorts, floris_records,
        "Mean Commanded Yaw Travel (deg)",
        args.output / "floris_grouped_bars.png",
    )

    print("\n=== Suggested Poster Captions ===")
    print(
        "Fig. 1: FAST.Farm Dynamic Evaluation (45-min Episodes). "
        "Mean ± 1 SD across training seeds (baselines are deterministic)."
    )
    print(
        "Fig. 2: FLORIS Steady-State Evaluation (45-min Episodes). "
        "Mean ± 1 SD across training seeds (baselines are deterministic)."
    )


if __name__ == "__main__":
    main()