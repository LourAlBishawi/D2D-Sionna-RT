import csv
from pathlib import Path
from statistics import mean, stdev


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize_group(rows, name):
    metrics = [
        "cellular_ideal_rate_mbps",
        "d2d_ideal_rate_mbps",
        "network_ideal_rate_mbps",
        "additional_cellular_outages"
    ]

    output = []

    for metric in metrics:
        values = [float(row[metric]) for row in rows]

        output.append({
            "group": name,
            "trials": len(values),
            "metric": metric,
            "mean": mean(values) if values else "",
            "sample_std": stdev(values) if len(values) > 1 else "",
            "minimum": min(values) if values else "",
            "maximum": max(values) if values else ""
        })

    return output


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    results = root / "Results"

    trials = read_rows(results / "building_random_trials.csv")

    if not trials:
        raise ValueError("The random-trial file is empty.")

    feasible = []

    for row in trials:
        if (
            int(row["additional_cellular_outages"]) == 0
            and int(row["d2d_outage_links"]) == 0
        ):
            feasible.append(row)

    best = max(
        trials,
        key=lambda row: float(row["network_ideal_rate_mbps"])
    )

    print("Random Allocation Feasibility Analysis")
    print("Fixed topology; D2D power: 10 dBm.")
    print()
    print(f"Random trials: {len(trials)}")
    print(f"Trials satisfying the protection constraints: {len(feasible)}")

    print()
    print("Highest network-rate random trial:")
    print(f"Allocation seed: {best['allocation_seed']}")
    print(
        "Network ideal rate: "
        f"{float(best['network_ideal_rate_mbps']):.6f} Mbit/s"
    )
    print(
        "Additional cellular outages: "
        f"{best['additional_cellular_outages']}"
    )
    print(f"D2D outage links: {best['d2d_outage_links']}")

    stats = summarize_group(trials, "AllRandom")
    stats.extend(summarize_group(feasible, "FeasibleRandom"))

    if feasible:
        best_feasible = max(
            feasible,
            key=lambda row: float(row["network_ideal_rate_mbps"])
        )

        print()
        print("Feasible random allocations:")
        print(
            "Mean network ideal rate: "
            f"{mean(float(row['network_ideal_rate_mbps']) for row in feasible):.6f}"
            " Mbit/s"
        )
        print(
            "Best network ideal rate: "
            f"{float(best_feasible['network_ideal_rate_mbps']):.6f}"
            " Mbit/s"
        )
        print(f"Best feasible allocation seed: {best_feasible['allocation_seed']}")

    comparisons = []

    sources = [
        ("GreedyFixed10dBm", "building_greedy_fixed10_summary.csv"),
        ("GreedyVariablePower", "building_greedy_summary.csv")
    ]

    for name, filename in sources:
        saved = read_rows(results / filename)

        if len(saved) != 1:
            raise ValueError(f"Expected one summary row: {filename}")

        greedy = saved[0]

        if (
            int(greedy["additional_cellular_outages"]) != 0
            or int(greedy["d2d_outage_links"]) != 0
        ):
            raise ValueError(f"Greedy constraints failed: {name}")

        for metric in [
            "d2d_ideal_rate_mbps",
            "network_ideal_rate_mbps"
        ]:
            value = float(greedy[metric])

            for group_name, group in [
                ("AllRandom", trials),
                ("FeasibleRandom", feasible)
            ]:
                better = sum(
                    float(row[metric]) > value + 1e-9
                    for row in group
                )

                comparisons.append({
                    "greedy_method": name,
                    "greedy_active_d2d_pairs": int(
                        greedy["active_d2d_pairs"]
                    ),
                    "metric": metric,
                    "greedy_value": value,
                    "random_group": group_name,
                    "random_trials": len(group),
                    "random_trials_strictly_above_greedy": better,
                    "percent_strictly_above_greedy": (
                        100 * better / len(group) if group else ""
                    )
                })

        print()
        print(f"Method: {name}")
        print(
            "Active D2D pairs: "
            f"{greedy['active_d2d_pairs']}"
        )
        print(
            "Network ideal rate: "
            f"{float(greedy['network_ideal_rate_mbps']):.6f} Mbit/s"
        )

        for row in comparisons:
            if (
                row["greedy_method"] == name
                and row["metric"] == "network_ideal_rate_mbps"
            ):
                print(
                    f"{row['random_group']} trials with higher network rate: "
                    f"{row['random_trials_strictly_above_greedy']} / "
                    f"{row['random_trials']}"
                )

    save_rows(
        results / "building_random_feasibility_statistics.csv",
        stats
    )

    save_rows(
        results / "building_random_vs_greedy.csv",
        comparisons
    )

    print()
    print("Two analysis CSV files were saved.")
    print("FeasibleRandom is a filtered subset, not a separate algorithm.")
    print("Variable-power Greedy uses a different power budget.")
    print("These are empirical comparisons on one fixed topology.")


if __name__ == "__main__":
    main()
