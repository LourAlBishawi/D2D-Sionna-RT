import csv
import json
import random
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType

from building_order_allocator import allocate, check_constraints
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
    exp = settings["experiment"].copy()
    exp["due_power_levels_dbm"] = [10.0]

    if exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    if not 0 < config["num_cues"] <= config["num_rbs"]:
        raise ValueError("Each cellular user requires a separate RB.")

    if not (
        config["due_min_tx_power_dBm"] <= 10
        <= config["due_max_tx_power_dBm"]
    ):
        raise ValueError("10 dBm is outside the configured power limits.")

    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

    sim = CorrectedSimulator(config)
    sim.reset()

    channels = load_channels(
        results / "building_subcarrier_gains_100k.csv", config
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

    protected = {
        row["link"] for row in base_rows
        if not row["sinr_outage"]
    }

    with (results / "building_greedy_fixed10_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        reference_rows = list(csv.DictReader(file))

    if len(reference_rows) != 1:
        raise ValueError("Expected one reference summary.")

    reference = reference_rows[0]
    original_order = sorted(sim.devices.dues)

    summaries = []
    decisions_saved = []
    orders_saved = []
    unique_orders = set()

    print("Greedy Processing-Order Sensitivity")
    print("Fixed topology: seed 42")
    print("D2D power: 10 dBm")
    print("Trial 0: original sorted order")
    print("Trials 1-29: shuffled orders using seeds 0-28")
    print()

    for trial in range(30):
        order = list(original_order)
        order_seed = ""

        if trial > 0:
            order_seed = trial - 1
            random.Random(order_seed).shuffle(order)

        unique_orders.add(tuple(order))

        actions, decisions = allocate(
            cue_actions, sim, channels, config, exp,
            protected, pair_order=order
        )

        rows, _ = evaluate_actions(
            actions, channels, config, exp, "GreedyOrderTrial"
        )

        if not check_constraints(rows, protected):
            raise ValueError(f"Protection failed in trial {trial}.")

        summary = summarize(rows, base_rows, "GreedyOrderTrial")
        summary["trial"] = trial
        summary["order_seed"] = order_seed
        summary["unscheduled_d2d_pairs"] = (
            len(order) - summary["active_d2d_pairs"]
        )

        if trial == 0:
            for metric in [
                "cellular_ideal_rate_mbps",
                "d2d_ideal_rate_mbps",
                "network_ideal_rate_mbps",
                "active_d2d_pairs",
                "additional_cellular_outages"
            ]:
                if not isclose(
                    float(summary[metric]),
                    float(reference[metric]),
                    rel_tol=1e-9,
                    abs_tol=1e-12
                ):
                    raise ValueError(f"Original-order mismatch: {metric}")

        summaries.append(summary)

        for position, ids in enumerate(order):
            orders_saved.append({
                "trial": trial,
                "order_seed": order_seed,
                "position": position + 1,
                "link": ":".join(ids)
            })

        for decision in decisions:
            item = dict(decision)
            item["trial"] = trial
            decisions_saved.append(item)

        print(
            f"Trial {trial:>2}: "
            f"admitted={summary['active_d2d_pairs']}, "
            f"D2D={summary['d2d_ideal_rate_mbps']:.6f}, "
            f"network={summary['network_ideal_rate_mbps']:.6f}"
        )

    stats = []

    for metric in [
        "active_d2d_pairs",
        "cellular_ideal_rate_mbps",
        "d2d_ideal_rate_mbps",
        "network_ideal_rate_mbps"
    ]:
        values = [row[metric] for row in summaries]

        stats.append({
            "metric": metric,
            "trials": len(values),
            "mean": mean(values),
            "sample_std": stdev(values),
            "minimum": min(values),
            "maximum": max(values)
        })

    save_csv(results / "building_order_trials.csv", summaries)
    save_csv(results / "building_order_sequences.csv", orders_saved)
    save_csv(results / "building_order_decisions.csv", decisions_saved)
    save_csv(results / "building_order_statistics.csv", stats)

    print()
    print("Metric                                  Mean       Std        Min        Max")
    print("-" * 80)

    for row in stats:
        print(
            f"{row['metric']:<37} "
            f"{row['mean']:>10.4f} "
            f"{row['sample_std']:>10.4f} "
            f"{row['minimum']:>10.4f} "
            f"{row['maximum']:>10.4f}"
        )

    print()
    print(f"Unique processing orders: {len(unique_orders)}")
    print("Original-order reference check passed.")
    print("Protection constraints passed in every trial.")
    print("Four CSV files were saved.")
    print("Descriptive order sensitivity on one fixed topology.")
    print("No exhaustive search or global optimality claim.")


if __name__ == "__main__":
    main()
