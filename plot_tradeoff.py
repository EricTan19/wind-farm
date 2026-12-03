import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_poster_results import (
    CONTROLLERS,
    DEFAULT_OUT,
    IPPO_DIR,
    MAPPO_DIR,
    collect_records,
    load_runs,
    summarize,
)

# Explicit (dx, dy, ha, va) label offsets to prevent any overlap.
OFFSETS = {
    "Static Lookup": (-8, 10, "right", "bottom"),
    "IPPO Shared [Chang.]": (-6, 18, "right", "bottom"),
    "IPPO Difference [Chang.]": (-4, -14, "right", "top"),
    "Greedy": (8, 18, "left", "bottom"),
    "MAPPO Shared [Chang.]": (-4, -22, "right", "top"),
    "MAPPO Difference [Chang.]": (14, 6, "left", "bottom"),
    "IPPO Difference [Const.]": (-10, -36, "right", "top"),
    "MAPPO Difference [Const.]": (10, 4, "left", "bottom"),
    "MAPPO Shared [Const.]": (12, 2, "left", "center"),
    "IPPO Shared [Const.]": (-10, -14, "right", "top"),
}


def pareto_frontier(points):
    """Return non-dominated (yaw, energy) points sorted by ascending yaw (minimize yaw, maximize energy)."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier = []
    best_energy = -np.inf
    for yaw, energy in ordered:
        if energy > best_energy:
            frontier.append((yaw, energy))
            best_energy = energy
    return frontier


def plot_panel(ax, cohorts, records, x_label):
    pts_for_frontier = []
    plotted = []

    for training, inflow, marker, size, alpha, tag in cohorts:
        for key, label, color, _, is_det in CONTROLLERS:
            runs = records.get((training, inflow, key), [])
            if not runs and is_det and inflow == "changing":
                runs = records.get(("changing", "changing", key), [])
            if not runs:
                continue
            ym, ys, _ = summarize(runs, "yaw_travel_deg")
            em, es, _ = summarize(runs, "energy_kwh")
            if is_det:
                m = "^" if key == "greedy_alignment" else "D"
                ax.scatter(ym, em, s=115, c=color, marker=m, edgecolors="#111111", linewidths=1.0, zorder=5)
                short = "Greedy" if key == "greedy_alignment" else "Static Lookup"
            else:
                ax.errorbar(
                    ym, em, xerr=ys, yerr=es,
                    fmt=marker, markersize=size, color=color, markeredgecolor="#111111",
                    markeredgewidth=0.9, elinewidth=1.2, capsize=3, alpha=alpha, zorder=4,
                )
                short = label + (f" [{tag}]" if tag else "")
            pts_for_frontier.append((ym, em))
            plotted.append((ym, em, short, color))

    # frontier = pareto_frontier(pts_for_frontier)
    # if len(frontier) >= 2:
    #     fx, fy = zip(*frontier)
    #     ax.plot(fx, fy, linestyle="--", color="#444444", linewidth=1.4, alpha=0.8, zorder=2, label="Pareto frontier")

    for ym, em, short, _ in plotted:
        dx, dy, ha, va = OFFSETS.get(short, (6, 8, "left", "bottom"))
        ax.annotate(
            short, (ym, em), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, fontweight="semibold", color="#1a1a1a", ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7, shrinkA=0, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82),
            zorder=6,
        )

    ax.set_xlabel(x_label, fontweight="bold")
    ax.set_ylabel("Mean Farm Energy (kWh)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.set_xlim(20, xmax + 14)
    ax.set_ylim(ymin - 55, ymax + 75)
    ax.text(
        0.03, 0.96, "↖ Ideal: high energy, low yaw",
        transform=ax.transAxes, ha="left", va="top", fontsize=9.0,
        fontweight="bold", color="#1e8449",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#1e8449", lw=0.8, alpha=0.9),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "energy_yaw_tradeoff.png")
    args = parser.parse_args()

    ff_records = collect_records(
        load_runs(IPPO_DIR / "fastfarm_comparison.json"),
        load_runs(MAPPO_DIR / "fastfarm_comparison.json"),
    )

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(9.2, 5.4))

    plot_panel(
        ax,
        [
            ("changing", "changing", "o", 9.0, 0.95, "Changing"),
            ("constant", "changing", "s", 7.8, 0.85, "Constant"),
        ],
        ff_records,
        "Mean Measured Yaw Travel (deg)",
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#111111", markersize=8.5, label="RL: Train Changing"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markeredgecolor="#111111", markersize=7.5, label="RL: Train Constant"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#7f8c8d", markeredgecolor="#111111", markersize=9, label="Greedy Alignment"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#2c3e50", markeredgecolor="#111111", markersize=8, label="Static FLORIS Lookup"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True, fontsize=9.0)

    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
