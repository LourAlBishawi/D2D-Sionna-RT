import csv
import json
import random
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType

from run_building_cellular_baseline import load_channels, save_csv
from run_building_random_reuse import evaluate_actions, summarize


def main():
    root = Path(__file__).resolve().parent.parent
    results = root / "Results"

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    config = settings["simulator"].copy()
    exp = settings["experiment"]

    seeds = list(range(100))
    due_power = 10.0

    if exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    if not 0 < config["num_cues"] <= config["num_rbs"]:
        raise ValueError("Each cellular user requires a separate RB.")

    if due_power not in exp["due_power_levels_dbm"]:
        raise ValueError("The selected D2D power is not an allowed level.")

    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

    sim = CorrectedSimulator(config)
    sim.reset()

    channels = load_channels(
        results / "building_subcarrier_gains_100k.csv",
        config
    )

    bs = sim.devices["mbs"]
    cue_actions = {}

    for rb, cue_id in enumerate(sorted(sim.devices.cues)):
        cue = sim.devices.cues[cue_id]

        cue_actions[(cue.id, bs.id)] = Action(
            cue, bs, LinkType.UPLINK,
            rb, exp["cue_tx_power_dbm"]
        )

    base_rows, _ = evaluate_actions(
        cue_actions, channels, config, exp, "CellularOnly"
    )

    with (results / "building_cellular_baseline.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        saved_base = {
            row["link"]: row for row in csv.DictReader(file)
        }

    if set(saved_base) != {row["link"] for row in base_rows}:
        raise ValueError("Saved baseline links do not match.")

    for row in base_rows:
        old = saved_base[row["link"]]

        if not isclose(
            row["ideal_rate_mbps"],
            float(old["ideal_rate_mbps"]),
            rel_tol=1e-9,
            abs_tol=1e-12
        ):
            raise ValueError("Saved baseline rate does not match.")

        if row["sinr_threshold_db"] != float(old["sinr_threshold_db"]):
            raise ValueError("Saved baseline threshold does not match.")

        if row["sinr_outage"] != (old["sinr_outage"] == "True"):
            raise ValueError("Saved baseline outage does not match.")

    base_rates = {
        row["link"]: row["ideal_rate_mbps"] for row in base_rows
    }

    trial_rows = []
    link_rows = []
    allocation_patterns = set()

    print("Repeated Random RB Allocation")
    print("Fixed topology: seed 42")
    print("Allocation seeds: 0 to 99")
    print("D2D transmit power: 10 dBm per active pair")
    print("All four cellular transmissions remain active.")
    print()

    for index, seed in enumerate(seeds):
        rng = random.Random(seed)
        actions = dict(cue_actions)
        pattern = []

        for ids in sorted(sim.devices.dues):
            tx, rx = sim.devices.dues[ids]
            rb = rng.randrange(config["num_rbs"])
            pattern.append(rb)

            actions[ids] = Action(
                tx, rx, LinkType.SIDELINK, rb, due_power
            )

        allocation_patterns.add(tuple(pattern))

        rows, _ = evaluate_actions(
            actions, channels, config, exp, "RandomReuse"
        )

        for row in rows:
            if row["link_type"] == "Cellular":
                if row["ideal_rate_mbps"] > base_rates[row["link"]] + 1e-9:
                    raise ValueError("Unexpected cellular rate increase.")

            item = dict(row)
            item["allocation_seed"] = seed
            link_rows.append(item)

        summary = summarize(rows, base_rows, "RandomReuse")
        summary["allocation_seed"] = seed
        trial_rows.append(summary)

        if (index + 1) % 10 == 0:
            print(f"Completed trials: {index + 1} / {len(seeds)}")

    with (results / "building_random_reuse_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        old_random = [
            row for row in csv.DictReader(file)
            if row["case"] == "RandomReuse"
        ]

    reference = [
        row for row in trial_rows
        if row["allocation_seed"] == exp["initial_seed"]
    ]

    if len(old_random) != 1 or len(reference) != 1:
        raise ValueError("Expected reference trial was not found.")

    metrics = [
        "cellular_ideal_rate_mbps",
        "d2d_ideal_rate_mbps",
        "network_ideal_rate_mbps",
        "total_cellular_outages",
        "additional_cellular_outages",
        "cellular_outage_percent",
        "d2d_outage_links"
    ]

    statistics_rows = []

    for metric in metrics:
        if not isclose(
            reference[0][metric],
            float(old_random[0][metric]),
            rel_tol=1e-9,
            abs_tol=1e-12
        ):
            raise ValueError(f"Reference trial mismatch: {metric}")

        values = [row[metric] for row in trial_rows]

        statistics_rows.append({
            "metric": metric,
            "trials": len(values),
            "mean": mean(values),
            "sample_std": stdev(values),
            "minimum": min(values),
            "maximum": max(values)
        })

    zero_additional = sum(
        row["additional_cellular_outages"] == 0
        for row in trial_rows
    )

    save_csv(
        results / "building_random_trials.csv",
        trial_rows
    )

    save_csv(
        results / "building_random_trials_links.csv",
        link_rows
    )

    save_csv(
        results / "building_random_trials_statistics.csv",
        statistics_rows
    )

    metadata = {
        "topology_file": "Configs/topology_seed_42.json",
        "channel_file": "Results/building_subcarrier_gains_100k.csv",
        "allocation_seeds": seeds,
        "d2d_power_dbm": due_power,
        "cue_power_dbm": exp["cue_tx_power_dbm"],
        "cue_threshold_db": exp["cue_sinr_threshold_db"],
        "due_threshold_db": exp["due_sinr_threshold_db"],
        "unique_allocation_patterns": len(allocation_patterns),
        "trials_without_additional_cellular_outages": zero_additional,
        "interpretation": "Allocation variability on one fixed topology"
    }

    target = root / "Configs" / "building_random_trials.json"

    with target.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print()
    print("Metric                                  Mean       Std        Min        Max")
    print("-" * 80)

    for row in statistics_rows:
        print(
            f"{row['metric']:<37} "
            f"{row['mean']:>10.4f} "
            f"{row['sample_std']:>10.4f} "
            f"{row['minimum']:>10.4f} "
            f"{row['maximum']:>10.4f}"
        )

    print()
    print(f"Unique allocation patterns: {len(allocation_patterns)}")
    print(
        "Trials without additional cellular outages: "
        f"{zero_additional} / {len(seeds)}"
    )
    print("Saved baseline and reference allocation checks passed.")
    print("Three CSV files and the experiment configuration were saved.")
    print("Standard deviation describes allocation variability.")
    print("Results apply to the fixed topology and channel table.")


if __name__ == "__main__":
    main()
