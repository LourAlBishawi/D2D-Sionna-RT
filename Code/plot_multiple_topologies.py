import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    source = (
        root / "Results" / "MultipleTopologies"
        / "per_topology_comparison.csv"
    )

    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    seeds = [43, 44, 45, 46, 47]

    methods = [
        "CellularOnly",
        "RandomReuse",
        "GreedyFixed10dBm",
        "GreedyVariablePower"
    ]

    labels = [
        "Cellular only",
        "Random\n10 dBm",
        "Greedy fixed\n10 dBm",
        "Greedy variable\n0-20 dBm"
    ]

    colors = ["#777777", "#0072B2", "#009E73", "#D55E00"]
    markers = ["o", "s", "^", "D"]

    lookup = {}

    for row in rows:
        key = (int(row["topology_seed"]), row["method"])

        if key in lookup:
            raise ValueError(f"Duplicate result: {key}")

        lookup[key] = row

    expected = {
        (seed, method)
        for seed in seeds
        for method in methods
    }

    if set(lookup) != expected:
        raise ValueError("Expected five topologies and four methods.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    x = np.arange(len(seeds))
    offsets = [-0.18, -0.06, 0.06, 0.18]

    for method, label, color, marker, offset in zip(
        methods, labels, colors, markers, offsets
    ):
        rates = [
            float(lookup[(seed, method)]["network_ideal_rate_mbps"])
            for seed in seeds
        ]

        axes[0].scatter(
            x + offset, rates,
            color=color,
            marker=marker,
            s=48,
            label=label.replace("\n", ": ")
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].set_xlabel("Topology seed")
    axes[0].set_ylabel("Sum ideal Shannon rate (Mbit/s)")
    axes[0].set_title("(a) Network rate by topology")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="lower left")

    pre_existing = []
    additional = []

    for method in methods:
        total_percent = mean(
            float(lookup[(seed, method)]["cellular_outage_percent"])
            for seed in seeds
        )

        baseline_percent = mean(
            float(lookup[(seed, "CellularOnly")]["cellular_outage_percent"])
            for seed in seeds
        )

        extra_percent = total_percent - baseline_percent

        if extra_percent < -1e-9:
            raise ValueError("Unexpected reduction below baseline outage.")

        pre_existing.append(baseline_percent)
        additional.append(max(0.0, extra_percent))

    positions = np.arange(len(methods))

    axes[1].bar(
        positions, pre_existing,
        width=0.6, color="#999999",
        label="Pre-existing"
    )

    axes[1].bar(
        positions, additional,
        bottom=pre_existing,
        width=0.6, color="#E69F00",
        hatch="//", label="Additional after D2D reuse"
    )

    for i in range(len(methods)):
        total = pre_existing[i] + additional[i]

        axes[1].text(
            positions[i], total + 1.5,
            f"{total:.1f}%",
            ha="center", va="bottom"
        )

    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Mean cellular outage (%)")
    axes[1].set_title("(b) Cellular outages across topologies")
    axes[1].legend(loc="upper left")

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Five additional synthetic topologies",
        fontsize=13
    )

    fig.text(
        0.5, 0.025,
        "Random: mean of 100 allocations per topology. "
        "Greedy: original sorted pair order.\n"
        "Each topology has equal weight. "
        "Cellular and D2D thresholds: 0 dB.\n"
        "Greedy protection applies to initially feasible cellular links.",
        ha="center", va="bottom", fontsize=8
    )

    fig.tight_layout(rect=[0, 0.19, 1, 0.94])

    folder = root / "Figures"
    folder.mkdir(exist_ok=True)

    for extension in ["pdf", "png"]:
        target = folder / f"multiple_topology_comparison.{extension}"

        fig.savefig(
            target, dpi=600,
            bbox_inches="tight", facecolor="white"
        )

        print(f"Figure saved to: {target}")

    plt.close(fig)

    print("Source: Results/MultipleTopologies/per_topology_comparison.csv")
    print("Five topologies plotted.")
    print("Random points represent within-topology means.")
    print("Figure generation completed.")


if __name__ == "__main__":
    main()
