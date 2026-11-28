import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    source = root / "Results" / "building_allocation_comparison_extended.csv"

    with source.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    cases = [
        "CellularOnly", "RandomReuse",
        "GreedyFixed10dBm", "GreedyReuse"
    ]
    data = {}

    for row in records:
        case = row["case"]

        if case in data:
            raise ValueError(f"Duplicate case: {case}")

        data[case] = row

    if set(data) != set(cases):
        raise ValueError("Expected comparison cases were not found.")

    cellular = []
    d2d = []
    original_outages = []
    additional_outages = []

    for case in cases:
        row = data[case]

        cellular.append(float(row["cellular_ideal_rate_mbps"]))
        d2d.append(float(row["d2d_ideal_rate_mbps"]))
        original_outages.append(
            int(row["pre_existing_cellular_outages"])
        )
        additional_outages.append(
            int(row["additional_cellular_outages"])
        )

    labels = [
        "Cellular only",
        "Random reuse\nD2D: 10 dBm",
        "Greedy fixed\nD2D: 10 dBm",
        "Greedy variable\nD2D: 0-20 dBm"
    ]

    x = np.arange(len(cases))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        x, cellular, width=0.58,
        color="#0072B2", label="Cellular"
    )

    axes[0].bar(
        x, d2d, bottom=cellular, width=0.58,
        color="#E69F00", label="D2D"
    )

    for i in range(len(cases)):
        total = cellular[i] + d2d[i]

        axes[0].text(
            x[i], total + 0.4,
            f"{total:.2f}",
            ha="center", va="bottom"
        )

    maximum_rate = max(
        cellular[i] + d2d[i] for i in range(len(cases))
    )

    axes[0].set_ylim(0, maximum_rate * 1.27)
    axes[0].set_ylabel("Sum ideal Shannon rate (Mbit/s)")
    axes[0].set_title("(a) Cellular and D2D rates")
    axes[0].legend(loc="upper left")

    axes[1].bar(
        x, original_outages, width=0.58,
        color="#999999", label="Pre-existing"
    )

    axes[1].bar(
        x, additional_outages,
        bottom=original_outages,
        width=0.58,
        color="#D55E00",
        hatch="//",
        label="Additional after D2D reuse"
    )

    for i in range(len(cases)):
        total = original_outages[i] + additional_outages[i]

        axes[1].text(
            x[i], total + 0.08,
            f"{total}/4",
            ha="center", va="bottom"
        )

    axes[1].set_ylim(0, 4)
    axes[1].set_yticks([0, 1, 2, 3, 4])
    axes[1].set_ylabel("Cellular links below threshold")
    axes[1].set_title("(b) Cellular outages")
    axes[1].legend(loc="upper left")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Synthetic building scene - topology seed 42",
        fontsize=13, y=0.98
    )

    fig.text(
        0.5, 0.035,
        "One random allocation; fixed greedy processing order. "
        "Cellular threshold: 0 dB.\n"
        "Greedy protects initially feasible cellular links; "
        "the pre-existing outage remains included.",
        ha="center", va="bottom", fontsize=8
    )

    fig.tight_layout(rect=[0, 0.15, 1, 0.94])

    folder = root / "Figures"
    folder.mkdir(exist_ok=True)

    for extension in ["pdf", "png"]:
        target = folder / f"building_allocation_comparison_extended.{extension}"

        fig.savefig(
            target,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

        print(f"Figure saved to: {target}")

    plt.close(fig)

    print("Source: Results/building_allocation_comparison_extended.csv")
    print("Single-topology comparison; no confidence intervals.")
    print("Figure generation completed.")


if __name__ == "__main__":
    main()
