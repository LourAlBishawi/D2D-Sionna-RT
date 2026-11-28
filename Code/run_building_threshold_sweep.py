import csv
import json
from math import isclose
from pathlib import Path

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

    thresholds = [0.0, 3.0, 6.0, 10.0]
    exp["due_power_levels_dbm"] = [10.0]
    exp["due_sinr_threshold_db"] = 0.0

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

    with (results / "building_greedy_fixed10_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        reference_rows = list(csv.DictReader(file))

    if len(reference_rows) != 1:
        raise ValueError("Expected one fixed-power reference row.")

    reference = reference_rows[0]
    pair_order = sorted(sim.devices.dues)

    summaries = []
    link_rows = []
    decision_rows = []
    protected_reference = None

    print("Building Cellular-Threshold Sweep")
    print("Fixed topology: seed 42")
    print("D2D power: 10 dBm")
    print("D2D threshold: 0 dB")
    print("Original sorted D2D processing order.")
    print()
    print(
        "CUE threshold  Protected  D2D admitted  New outages"
        "   CUE rate   D2D rate   Total rate"
    )
    print("-" * 95)

    for threshold in thresholds:
        trial_exp = exp.copy()
        trial_exp["cue_sinr_threshold_db"] = threshold

        base_rows, _ = evaluate_actions(
            cue_actions, channels, config,
            trial_exp, "CellularOnly"
        )

        protected = {
            row["link"] for row in base_rows
            if not row["sinr_outage"]
        }

        if protected_reference is None:
            protected_reference = protected
        elif protected != protected_reference:
            raise ValueError(
                "Protected cellular set changed across thresholds. "
                "Review the experiment before comparing results."
            )

        actions, decisions = allocate(
            cue_actions, sim, channels, config,
            trial_exp, protected, pair_order=pair_order
        )

        rows, _ = evaluate_actions(
            actions, channels, config,
            trial_exp, "GreedyThresholdSweep"
        )

        if not check_constraints(rows, protected):
            raise ValueError(f"Protection failed at {threshold} dB.")

        summary = summarize(
            rows, base_rows, "GreedyThresholdSweep"
        )

        summary["cue_threshold_db"] = threshold
        summary["due_threshold_db"] = trial_exp["due_sinr_threshold_db"]
        summary["protected_cellular_links"] = len(protected)
        summary["unscheduled_d2d_pairs"] = (
            len(pair_order) - summary["active_d2d_pairs"]
        )

        if summary["additional_cellular_outages"] != 0:
            raise ValueError("An additional cellular outage was introduced.")

        if threshold == 0.0:
            for metric in [
                "active_d2d_pairs",
                "cellular_ideal_rate_mbps",
                "d2d_ideal_rate_mbps",
                "network_ideal_rate_mbps",
                "additional_cellular_outages"
            ]:
                if not isclose(
                    float(summary[metric]),
                    float(reference[metric]),
                    rel_tol=1e-9,
                    abs_tol=1e-12
                ):
                    raise ValueError(f"0 dB reference mismatch: {metric}")

        summaries.append(summary)

        for row in rows:
            item = dict(row)
            item["cue_threshold_db"] = threshold
            link_rows.append(item)

        for decision in decisions:
            item = dict(decision)
            item["cue_threshold_db"] = threshold
            decision_rows.append(item)

        print(
            f"{threshold:>9.1f} dB "
            f"{len(protected):>9} "
            f"{summary['active_d2d_pairs']:>13} "
            f"{summary['additional_cellular_outages']:>12} "
            f"{summary['cellular_ideal_rate_mbps']:>10.6f} "
            f"{summary['d2d_ideal_rate_mbps']:>10.6f} "
            f"{summary['network_ideal_rate_mbps']:>12.6f}"
        )

    save_csv(
        results / "building_threshold_summary.csv",
        summaries
    )
    save_csv(
        results / "building_threshold_links.csv",
        link_rows
    )
    save_csv(
        results / "building_threshold_decisions.csv",
        decision_rows
    )

    metadata = {
        "topology_file": "Configs/topology_seed_42.json",
        "channel_file": "Results/building_subcarrier_gains_100k.csv",
        "cue_thresholds_db": thresholds,
        "due_threshold_db": exp["due_sinr_threshold_db"],
        "due_power_levels_dbm": exp["due_power_levels_dbm"],
        "cue_tx_power_dbm": exp["cue_tx_power_dbm"],
        "pair_order": [":".join(ids) for ids in pair_order],
        "protected_cellular_links": sorted(protected_reference),
        "sinr_metric": "Rate-equivalent SINR",
        "scope": "One fixed topology and channel table"
    }

    target = root / "Configs" / "building_threshold_sweep.json"

    with target.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print()
    print("All rates are ideal Shannon rates in Mbit/s.")
    print("The same cellular links were protected at every threshold.")
    print("The pre-existing cellular outage remains included.")
    print("0 dB reference comparison passed.")
    print("All protection checks passed.")
    print("Three CSV files and the experiment configuration were saved.")


if __name__ == "__main__":
    main()
