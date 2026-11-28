import csv
from pathlib import Path


def summarize(rows, case, link_type):
    selected = []

    for row in rows:
        if row["case"] == case and row["link_type"] == link_type:
            selected.append(row)

    count = len(selected)
    outages = 0
    sum_rate = 0.0

    for row in selected:
        sum_rate += float(row["ideal_rate_mbps"])

        if row["sinr_outage"] == "True":
            outages += 1

    outage_percent = ""

    if count > 0:
        outage_percent = 100.0 * outages / count

    return {
        "case": case,
        "link_type": link_type,
        "active_links": count,
        "outage_links": outages,
        "outage_percent": outage_percent,
        "sum_ideal_rate_mbps": sum_rate
    }


def main():
    root = Path(__file__).resolve().parent.parent
    source = root / "Results" / "initial_baseline.csv"

    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    results = []

    for case in ["CellularOnly", "RandomReuse"]:
        for link_type in ["Cellular", "D2D"]:
            results.append(summarize(rows, case, link_type))

    print("Initial Baseline Summary")
    print("Single topology; one random resource allocation.")
    print()

    for row in results:
        print(f"Case: {row['case']}")
        print(f"Link type: {row['link_type']}")
        print(f"Active links: {row['active_links']}")
        print(f"Links below threshold: {row['outage_links']}")

        if row["active_links"] > 0:
            print(f"Outage percentage: {row['outage_percent']:.2f}%")
        else:
            print("Outage percentage: N/A")

        print(
            "Sum ideal Shannon rate: "
            f"{row['sum_ideal_rate_mbps']:.6f} Mbit/s"
        )
        print()

    target = root / "Results" / "initial_baseline_summary.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"Summary saved to: {target}")


if __name__ == "__main__":
    main()
