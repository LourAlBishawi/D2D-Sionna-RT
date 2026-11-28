import csv
from pathlib import Path

from run_building_cellular_baseline import save_csv


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    root = Path(__file__).resolve().parent.parent
    results = root / "Results"

    random_rows = read_rows(
        results / "building_random_reuse_summary.csv"
    )

    greedy_rows = read_rows(
        results / "building_greedy_summary.csv"
    )

    fixed_rows = read_rows(
        results / "building_greedy_fixed10_summary.csv"
    )

    source = {}

    for row in random_rows + fixed_rows + greedy_rows:
        case = row["case"]

        if case in source:
            raise ValueError(f"Duplicate case: {case}")

        source[case] = row

    cases = [
        "CellularOnly", "RandomReuse",
        "GreedyFixed10dBm", "GreedyReuse"
    ]

    if set(source) != set(cases):
        raise ValueError("Expected comparison cases were not found.")

    rows = []

    for case in cases:
        item = source[case]

        row = {
            "case": case,
            "active_d2d_pairs": int(item["active_d2d_pairs"]),
            "pre_existing_cellular_outages": int(
                item["pre_existing_cellular_outages"]
            ),
            "additional_cellular_outages": int(
                item["additional_cellular_outages"]
            ),
            "total_cellular_outages": int(
                item["total_cellular_outages"]
            ),
            "cellular_outage_percent": float(
                item["cellular_outage_percent"]
            ),
            "d2d_outage_links": int(item["d2d_outage_links"]),
            "cellular_ideal_rate_mbps": float(
                item["cellular_ideal_rate_mbps"]
            ),
            "d2d_ideal_rate_mbps": float(
                item["d2d_ideal_rate_mbps"]
            ),
            "network_ideal_rate_mbps": float(
                item["network_ideal_rate_mbps"]
            )
        }

        rows.append(row)

    print("Building Allocation Comparison - Including Fixed Power")
    print("Single topology: seed 42")
    print("All rates are ideal Shannon rates in Mbit/s.")
    print()
    print(
        "Case               D2D   New CUE   CUE outage"
        "     CUE rate    D2D rate   Total rate"
    )
    print(
        "                      outages       (%)"
    )
    print("-" * 85)

    for row in rows:
        print(
            f"{row['case']:<18} "
            f"{row['active_d2d_pairs']:>3} "
            f"{row['additional_cellular_outages']:>9} "
            f"{row['cellular_outage_percent']:>12.2f} "
            f"{row['cellular_ideal_rate_mbps']:>12.6f} "
            f"{row['d2d_ideal_rate_mbps']:>11.6f} "
            f"{row['network_ideal_rate_mbps']:>12.6f}"
        )

    target = results / "building_allocation_comparison_extended.csv"
    save_csv(target, rows)

    print()
    print("The pre-existing cellular outage remains included.")
    print("RandomReuse: fixed D2D power of 10 dBm.")
    print("GreedyFixed10dBm: fixed D2D power of 10 dBm.")
    print("GreedyReuse: D2D power selected from 0, 5, 10, 15, 20 dBm.")
    print("Protection means meeting the configured SINR threshold.")
    print("No claim of global optimality or statistical significance.")
    print(f"Comparison saved to: {target}")


if __name__ == "__main__":
    main()
