import csv
from pathlib import Path
from statistics import mean, stdev


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    folder = root / "Results" / "MultipleTopologies"

    with (folder / "all_summaries.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        source = list(csv.DictReader(file))

    seeds = [43, 44, 45, 46, 47]
    methods = [
        "CellularOnly",
        "RandomReuse",
        "GreedyFixed10dBm",
        "GreedyVariablePower"
    ]

    metrics = [
        "active_d2d_pairs",
        "pre_existing_cellular_outages",
        "additional_cellular_outages",
        "cellular_outage_percent",
        "d2d_outage_links",
        "cellular_ideal_rate_mbps",
        "d2d_ideal_rate_mbps",
        "network_ideal_rate_mbps"
    ]

    per_topology = []

    for seed in seeds:
        for method in methods:
            selected = [
                row for row in source
                if int(row["topology_seed"]) == seed
                and row["case"] == method
            ]

            expected = 100 if method == "RandomReuse" else 1

            if len(selected) != expected:
                raise ValueError(
                    f"Unexpected run count: seed {seed}, {method}"
                )

            if method == "RandomReuse":
                allocation_seeds = {
                    int(row["allocation_seed"]) for row in selected
                }

                if allocation_seeds != set(range(100)):
                    raise ValueError("Random allocation seeds do not match.")

            item = {
                "topology_seed": seed,
                "method": method,
                "runs_within_topology": len(selected)
            }

            for metric in metrics:
                item[metric] = mean(
                    float(row[metric]) for row in selected
                )

            item["constraint_satisfaction_percent"] = 100 * mean(
                int(row["additional_cellular_outages"]) == 0
                and int(row["d2d_outage_links"]) == 0
                for row in selected
            )

            per_topology.append(item)

    aggregate = []
    aggregate_metrics = metrics + ["constraint_satisfaction_percent"]

    for method in methods:
        selected = [
            row for row in per_topology
            if row["method"] == method
        ]

        for metric in aggregate_metrics:
            values = [row[metric] for row in selected]

            aggregate.append({
                "method": method,
                "metric": metric,
                "topologies": len(values),
                "mean_across_topologies": mean(values),
                "sample_std_across_topologies": stdev(values),
                "minimum_topology_value": min(values),
                "maximum_topology_value": max(values)
            })

    save_csv(folder / "per_topology_comparison.csv", per_topology)
    save_csv(folder / "aggregate_comparison.csv", aggregate)

    print("Five-Topology Comparison")
    print("Each topology receives equal weight.")
    print("RandomReuse uses its 100-run mean within each topology.")
    print()
    print(
        "Method                 CUE rate   D2D rate  Network rate"
        "  CUE outage(%)  Constraints met(%)"
    )
    print("-" * 100)

    for method in methods:
        values = {
            row["metric"]: row["mean_across_topologies"]
            for row in aggregate
            if row["method"] == method
        }

        print(
            f"{method:<23} "
            f"{values['cellular_ideal_rate_mbps']:>10.6f} "
            f"{values['d2d_ideal_rate_mbps']:>10.6f} "
            f"{values['network_ideal_rate_mbps']:>12.6f} "
            f"{values['cellular_outage_percent']:>14.2f} "
            f"{values['constraint_satisfaction_percent']:>19.2f}"
        )

    print()
    print("Rates are ideal Shannon rates in Mbit/s.")
    print(
        "Constraints met: no additional cellular outages "
        "and no active D2D link below threshold."
    )
    print("CellularOnly has no active D2D links.")
    print("Total cellular outage includes pre-existing outages.")
    print("Standard deviations describe variation across five topologies.")
    print("Seed 42 remains a separate development case.")
    print("Two summary CSV files were saved.")


if __name__ == "__main__":
    main()
