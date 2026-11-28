import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    root = Path(__file__).resolve().parent.parent
    results = root / "Results"

    random_rows = read_rows(results / "building_random_trials.csv")
    greedy_rows = read_rows(results / "building_order_trials.csv")

    if not random_rows or not greedy_rows:
        raise ValueError("Trial results are missing.")

    original = [
        row for row in greedy_rows
        if int(row["trial"]) == 0
    ]

    if len(original) != 1:
        raise ValueError("Expected one original-order trial.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

    metrics = [
        ("d2d_ideal_rate_mbps", "(a) D2D rate"),
        ("network_ideal_rate_mbps", "(b) Network rate")
    ]

    for ax, (metric, title) in zip(axes, metrics):
        random_x = [
            float(row[metric]) for row in random_rows
        ]
        random_y = [
            int(row["additional_cellular_outages"])
            for row in random_rows
        ]

        greedy_x = [
            float(row[metric]) for row in greedy_rows
        ]
        greedy_y = [
            int(row["additional_cellular_outages"])
            for row in greedy_rows
        ]

        ax.scatter(
            random_x, random_y,
            color="#0072B2",
            marker="o",
            s=28,
            alpha=0.45,
            label=f"Random allocations (n={len(random_rows)})"
        )

        ax.scatter(
            greedy_x, greedy_y,
            color="#D55E00",
            marker="x",
            s=45,
            linewidths=1.3,
            label=f"Greedy processing orders (n={len(greedy_rows)})"
        )

        ax.scatter(
            [float(original[0][metric])],
            [int(original[0]["additional_cellular_outages"])],
            color="black",
            marker="*",
            s=130,
            zorder=5,
            label="Original greedy order"
        )

        largest_outage = max(random_y + greedy_y)

        ax.set_ylim(-0.2, largest_outage + 0.5)
        ax.set_yticks(range(largest_outage + 1))
        ax.set_xlabel("Sum ideal Shannon rate (Mbit/s)")
        ax.set_ylabel("Additional cellular outages")
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
        frameon=False
    )

    fig.suptitle(
        "Allocation and processing-order sensitivity - topology seed 42",
        fontsize=12,
        y=0.98
    )

    fig.text(
        0.5, 0.04,
        "Fixed D2D power: 10 dBm. One topology and channel table.\n"
        "One pre-existing cellular outage is excluded from the additional-outage count.\n"
        "Points may overlap. The samples are not paired.",
        ha="center",
        va="bottom",
        fontsize=8
    )

    fig.tight_layout(rect=[0, 0.18, 1, 0.82])

    folder = root / "Figures"
    folder.mkdir(exist_ok=True)

    for extension in ["pdf", "png"]:
        target = folder / f"building_trial_sensitivity.{extension}"

        fig.savefig(
            target,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

        print(f"Figure saved to: {target}")

    plt.close(fig)

    print(f"Random allocations plotted: {len(random_rows)}")
    print(f"Greedy processing orders plotted: {len(greedy_rows)}")
    print("No jitter was added to the outage counts.")
    print("Figure generation completed.")


if __name__ == "__main__":
    main()
