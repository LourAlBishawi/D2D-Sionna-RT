import json
import random
from pathlib import Path
from statistics import mean

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType

from building_order_allocator import allocate, check_constraints
from run_building_cellular_baseline import load_channels, save_csv
from run_building_random_reuse import evaluate_actions, summarize


def check_rates(rows, base_rates):
    for row in rows:
        if row["link_type"] == "Cellular":
            if row["ideal_rate_mbps"] > base_rates[row["link"]] + 1e-9:
                raise ValueError("Unexpected cellular rate increase.")


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    seeds = [43, 44, 45, 46, 47]
    allocation_seeds = list(range(100))

    original_exp = settings["experiment"]
    original_config = settings["simulator"]

    if original_exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    if not 0 < original_config["num_cues"] <= original_config["num_rbs"]:
        raise ValueError("Each cellular user requires a separate RB.")

    if 10.0 not in original_exp["due_power_levels_dbm"]:
        raise ValueError("10 dBm is not an allowed D2D power.")

    for power in original_exp["due_power_levels_dbm"]:
        if not (
            original_config["due_min_tx_power_dBm"]
            <= power
            <= original_config["due_max_tx_power_dBm"]
        ):
            raise ValueError("D2D power is outside configured limits.")

    output = root / "Results" / "MultipleTopologies"
    output.mkdir(exist_ok=True)

    all_summaries = []
    manifest = {
        "topology_seeds": seeds,
        "random_allocation_seeds": allocation_seeds,
        "simulator_config": original_config,
        "experiment_config": original_exp,
        "greedy_pair_order": "Sorted D2D pair IDs",
        "protection_rule": "Protect initially feasible cellular links",
        "topologies": []
    }

    for seed in seeds:
        print(f"\nProcessing topology seed {seed}...", flush=True)

        config = original_config.copy()
        exp = original_exp.copy()

        topology_path = root / "Configs" / f"topology_seed_{seed}.json"
        channel_path = (
            root / "Results"
            / f"building_subcarrier_gains_seed_{seed}.csv"
        )

        config["device_config_file"] = topology_path

        sim = CorrectedSimulator(config)
        sim.reset()

        channels = load_channels(channel_path, config)

        tx_ids = set(sim.devices.cues)
        rx_ids = {"mbs"}

        for ids in sim.devices.dues:
            tx_ids.add(ids[0])
            rx_ids.add(ids[1])

        expected_keys = {
            (str(tx), str(rx), rb, sc)
            for tx in tx_ids
            for rx in rx_ids
            for rb in range(config["num_rbs"])
            for sc in range(config["num_subcarriers"])
        }

        if set(channels) != expected_keys:
            raise ValueError(f"Incomplete channel table for seed {seed}.")

        folder = output / f"seed_{seed}"
        folder.mkdir(exist_ok=True)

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

        base_rates = {
            row["link"]: row["ideal_rate_mbps"]
            for row in base_rows
        }

        def make_summary(rows, case, allocation_seed=""):
            item = summarize(rows, base_rows, case)
            item["topology_seed"] = seed
            item["allocation_seed"] = allocation_seed
            item["protected_cellular_links"] = len(protected)
            item["unscheduled_d2d_pairs"] = (
                config["num_due_pairs"] - item["active_d2d_pairs"]
                if case != "CellularOnly" else ""
            )
            return item

        summaries = [make_summary(base_rows, "CellularOnly")]
        saved_links = []

        def keep_links(rows, allocation_seed=""):
            for row in rows:
                item = dict(row)
                item["topology_seed"] = seed
                item["allocation_seed"] = allocation_seed
                saved_links.append(item)

        keep_links(base_rows)

        random_summaries = []

        for allocation_seed in allocation_seeds:
            rng = random.Random(allocation_seed)
            actions = dict(cue_actions)

            for ids in sorted(sim.devices.dues):
                tx, rx = sim.devices.dues[ids]
                rb = rng.randrange(config["num_rbs"])

                actions[ids] = Action(
                    tx, rx, LinkType.SIDELINK, rb, 10.0
                )

            rows, _ = evaluate_actions(
                actions, channels, config, exp, "RandomReuse"
            )

            check_rates(rows, base_rates)

            item = make_summary(
                rows, "RandomReuse", allocation_seed
            )

            random_summaries.append(item)
            summaries.append(item)
            keep_links(rows, allocation_seed)

        print("Completed 100 random allocations.", flush=True)

        saved_decisions = []

        methods = [
            ("GreedyFixed10dBm", [10.0]),
            ("GreedyVariablePower", exp["due_power_levels_dbm"])
        ]

        for case, powers in methods:
            trial_exp = exp.copy()
            trial_exp["due_power_levels_dbm"] = list(powers)

            actions, decisions = allocate(
                cue_actions, sim, channels, config,
                trial_exp, protected,
                pair_order=sorted(sim.devices.dues)
            )

            rows, _ = evaluate_actions(
                actions, channels, config, trial_exp, case
            )

            if not check_constraints(rows, protected):
                raise ValueError(f"Protection failed: seed {seed}, {case}")

            check_rates(rows, base_rates)

            item = make_summary(rows, case)

            if item["additional_cellular_outages"] != 0:
                raise ValueError("An additional cellular outage occurred.")

            summaries.append(item)
            keep_links(rows)

            for decision in decisions:
                saved = dict(decision)
                saved["case"] = case
                saved["topology_seed"] = seed
                saved_decisions.append(saved)

        save_csv(folder / "summary.csv", summaries)
        save_csv(folder / "links.csv", saved_links)
        save_csv(folder / "greedy_decisions.csv", saved_decisions)

        all_summaries.extend(summaries)

        manifest["topologies"].append({
            "seed": seed,
            "topology_file": str(topology_path.relative_to(root)),
            "channel_file": str(channel_path.relative_to(root)),
            "protected_cellular_links": sorted(protected),
            "baseline_outage_links": [
                row["link"] for row in base_rows if row["sinr_outage"]
            ]
        })

        print(
            f"Baseline cellular outages: "
            f"{summaries[0]['total_cellular_outages']} / "
            f"{summaries[0]['cellular_links']}"
        )
        print(f"Protected cellular links: {len(protected)}")
        print(
            "Random mean network rate: "
            f"{mean(row['network_ideal_rate_mbps'] for row in random_summaries):.6f}"
            " Mbit/s"
        )

        for item in summaries[-2:]:
            print(
                f"{item['case']}: "
                f"D2D admitted={item['active_d2d_pairs']}, "
                f"additional CUE outages={item['additional_cellular_outages']}, "
                f"network rate={item['network_ideal_rate_mbps']:.6f} Mbit/s"
            )

        print(f"Results saved in: {folder}", flush=True)

    save_csv(output / "all_summaries.csv", all_summaries)

    with (root / "Configs" / "multiple_topology_evaluation.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=4)

    print()
    print("Five-topology evaluation completed.")
    print("All channel-table and protection checks passed.")
    print("Each topology has its own baseline and protected cellular set.")
    print("Random allocation trials are nested within each topology.")
    print("All rates are ideal Shannon rates in Mbit/s.")


if __name__ == "__main__":
    main()
