import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent.parent
    source = root / "Results" / "threshold_sweep_summary.csv"

    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    rows.sort(key=lambda row: float(row["cue_threshold_db"]))

    thresholds = []
    cue_rates = []
    due_rates = []
    network_rates = []
    admitted = []
    totals = []

    for row in rows:
        thresholds.append(float(row["cue_threshold_db"]))
        cue_rates.append(float(row["cue_sum_ideal_rate_mbps"]))
        due_rates.append(float(row["due_sum_ideal_rate_mbps"]))
        network_rates.append(float(row["network_sum_ideal_rate_mbps"]))

        count = int(row["admitted_d2d_pairs"])
        skipped = int(row["unscheduled_d2d_pairs"])

        admitted.append(count)
        totals.append(count + skipped)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "pdf.fonttype": 42
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.5), layout="constrained"
    )

    ax = axes[0]

    ax.plot(
        thresholds, cue_rates, "o-",
        color="#0072B2", label="Cellular"
    )
    ax.plot(
        thresholds, due_rates, "s--",
        color="#D55E00", label="D2D"
    )
    ax.plot(
        thresholds, network_rates, "^:",
        color="#333333", label="Network total"
    )

    ax.set_title("(a) Ideal-rate trade-off")
    ax.set_xlabel("Cellular SINR threshold (dB)")
    ax.set_ylabel("Sum ideal Shannon rate (Mbit/s)")
    ax.set_xticks(thresholds)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1]

    bars = ax.bar(
        thresholds, admitted, width=1.2,
        color="#56B4E9", edgecolor="#333333"
    )

    for bar, count, total in zip(bars, admitted, totals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + 0.15,
            f"{count}/{total}",
            ha="center",
            va="bottom"
        )

    ax.set_title("(b) D2D admission")
    ax.set_xlabel("Cellular SINR threshold (dB)")
    ax.set_ylabel("Admitted D2D pairs")
    ax.set_xticks(thresholds)
    ax.set_yticks(range(max(totals) + 1))
    ax.set_ylim(0, max(totals) + 1.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Single synthetic topology (seed 42)", fontsize=11)

    folder = root / "Figures"
    folder.mkdir(parents=True, exist_ok=True)

    pdf_path = folder / "threshold_sweep_seed_42.pdf"
    png_path = folder / "threshold_sweep_seed_42.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    print(f"PDF figure saved to: {pdf_path}")
    print(f"PNG figure saved to: {png_path}")
    print("Source: Results/threshold_sweep_summary.csv")
    print("Single-topology results; no confidence intervals estimated.")


if __name__ == "__main__":
    main()
