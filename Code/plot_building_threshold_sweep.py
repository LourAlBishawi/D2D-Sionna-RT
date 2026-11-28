import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent.parent
    results = root / "Results"

    with (results / "building_threshold_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        summaries = list(csv.DictReader(file))

    with (results / "building_threshold_links.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        links = list(csv.DictReader(file))

    with (root / "Configs" / "building_threshold_sweep.json").open(
        encoding="utf-8"
    ) as file:
        import json
        settings = json.load(file)

    protected = set(settings["protected_cellular_links"])

    summaries.sort(key=lambda row: float(row["cue_threshold_db"]))

    thresholds = []
    cellular = []
    d2d = []
    total = []
    minimum_sinrs = []
    admitted = []

    for row in summaries:
        threshold = float(row["cue_threshold_db"])

        selected = [
            item for item in links
            if float(item["cue_threshold_db"]) == threshold
            and item["link"] in protected
        ]

        if (
            len(selected) != len(protected)
            or {item["link"] for item in selected} != protected
            or not protected
        ):
            raise ValueError("Protected cellular links do not match.")

        thresholds.append(threshold)
        cellular.append(float(row["cellular_ideal_rate_mbps"]))
        d2d.append(float(row["d2d_ideal_rate_mbps"]))
        total.append(float(row["network_ideal_rate_mbps"]))
        admitted.append(int(row["active_d2d_pairs"]))

        minimum_sinrs.append(min(
            float(item["rate_equivalent_sinr_db"])
            for item in selected
        ))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    axes[0].plot(
        thresholds, cellular, "o-",
        color="#0072B2", label="Cellular"
    )
    axes[0].plot(
        thresholds, d2d, "s--",
        color="#E69F00", label="D2D"
    )
    axes[0].plot(
        thresholds, total, "^:",
        color="#333333", label="Network total"
    )

    axes[0].set_title("(a) Ideal-rate response")
    axes[0].set_ylabel("Sum ideal Shannon rate (Mbit/s)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend()

    axes[1].plot(
        thresholds, minimum_sinrs, "o-",
        color="#009E73",
        label="Minimum protected cellular rate-equivalent SINR"
    )
    axes[1].plot(
        thresholds, thresholds, "--",
        color="#333333",
        label="Required threshold"
    )

    axes[1].set_title("(b) Cellular protection")
    axes[1].set_ylabel("Rate-equivalent SINR (dB)")
    axes[1].set_ylim(0, max(minimum_sinrs + thresholds) + 4)
    axes[1].legend(loc="upper left")

    for ax in axes:
        ax.set_xlabel("Cellular SINR threshold (dB)")
        ax.set_xticks(thresholds)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    admission_text = ", ".join(
        f"{threshold:g} dB: {count}"
        for threshold, count in zip(thresholds, admitted)
    )

    fig.suptitle(
        "Cellular-threshold sensitivity - topology seed 42",
        fontsize=12
    )

    fig.text(
        0.5, 0.025,
        "D2D power: 10 dBm; D2D threshold: 0 dB; original processing order.\n"
        f"Admitted D2D pairs - {admission_text}.\n"
        "One pre-existing cellular outage remains. "
        "Lines connect tested settings only.",
        ha="center", va="bottom", fontsize=8
    )

    fig.tight_layout(rect=[0, 0.19, 1, 0.94])

    folder = root / "Figures"
    folder.mkdir(exist_ok=True)

    for extension in ["pdf", "png"]:
        target = folder / f"building_threshold_sweep.{extension}"

        fig.savefig(
            target, dpi=600,
            bbox_inches="tight", facecolor="white"
        )

        print(f"Figure saved to: {target}")

    plt.close(fig)

    print("Source: Results/building_threshold_summary.csv")
    print("Source: Results/building_threshold_links.csv")
    print("Single-topology threshold sensitivity figure completed.")


if __name__ == "__main__":
    main()
