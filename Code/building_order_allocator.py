import csv
import json
from math import isclose
from pathlib import Path

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType

from run_building_cellular_baseline import load_channels, save_csv
from run_building_random_reuse import evaluate_actions, summarize


def check_constraints(rows, protected):
    for row in rows:
        must_protect = (
            row["link_type"] == "D2D"
            or row["link"] in protected
        )

        if must_protect and row["sinr_outage"]:
            return False

    return True


def allocate(cue_actions, sim, channels, config, exp, protected, pair_order=None):
    actions = dict(cue_actions)
    decisions = []

    if pair_order is None:
        pair_order = sorted(sim.devices.dues)

    if (
        len(pair_order) != len(sim.devices.dues)
        or set(pair_order) != set(sim.devices.dues)
    ):
        raise ValueError("Pair order must contain every D2D pair once.")

    for ids in pair_order:
        tx, rx = sim.devices.dues[ids]

        best_action = None
        best_score = None

        for power in sorted(exp["due_power_levels_dbm"]):
            for rb in range(config["num_rbs"]):
                candidate = Action(
                    tx, rx, LinkType.SIDELINK, rb, power
                )

                trial = dict(actions)
                trial[ids] = candidate

                rows, _ = evaluate_actions(
                    trial, channels, config, exp, "GreedyReuse"
                )

                if not check_constraints(rows, protected):
                    continue

                score = sum(
                    row["ideal_rate_mbps"]
                    for row in rows
                    if row["link_type"] == "D2D"
                )

                if best_score is None or score > best_score + 1e-12:
                    best_score = score
                    best_action = candidate

        admitted = best_action is not None

        if admitted:
            actions[ids] = best_action

        decisions.append({
            "link": f"{tx.id}:{rx.id}",
            "admitted": admitted,
            "rb": best_action.rb if admitted else "",
            "tx_power_dbm": best_action.tx_pwr_dBm if admitted else "",
            "reason": (
                "Protected cellular and active D2D thresholds satisfied"
                if admitted else
                "No feasible candidate under earlier greedy decisions"
            )
        })

    return actions, decisions


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    config = settings["simulator"].copy()
    exp = settings["experiment"]

    if exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    if not 0 < config["num_cues"] <= config["num_rbs"]:
        raise ValueError("Each cellular user requires a separate RB.")

    powers = exp["due_power_levels_dbm"]

    if not powers:
        raise ValueError("No D2D power levels were provided.")

    for power in powers:
        if not (
            config["due_min_tx_power_dBm"]
            <= power
            <= config["due_max_tx_power_dBm"]
        ):
            raise ValueError("D2D power level is outside configured limits.")

    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

    sim = CorrectedSimulator(config)
    sim.reset()

    channels = load_channels(
        root / "Results" / "building_subcarrier_gains_100k.csv",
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

    with (root / "Results" / "building_cellular_baseline.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        saved = {
            row["link"]: row for row in csv.DictReader(file)
        }

    if set(saved) != {row["link"] for row in base_rows}:
        raise ValueError("Saved baseline links do not match.")

    for row in base_rows:
        old = saved[row["link"]]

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

    protected = {
        row["link"] for row in base_rows
        if not row["sinr_outage"]
    }

    actions, decisions = allocate(
        cue_actions, sim, channels, config, exp, protected
    )

    rows, details = evaluate_actions(
        actions, channels, config, exp, "GreedyReuse"
    )

    if not check_constraints(rows, protected):
        raise ValueError("Final protection constraints failed.")

    base_rates = {
        row["link"]: row["ideal_rate_mbps"] for row in base_rows
    }

    for row in rows:
        if row["link_type"] == "Cellular":
            if row["ideal_rate_mbps"] > base_rates[row["link"]] + 1e-9:
                raise ValueError("Unexpected cellular rate increase.")

    result = summarize(rows, base_rows, "GreedyReuse")
    admitted = sum(item["admitted"] for item in decisions)

    result["unscheduled_d2d_pairs"] = len(decisions) - admitted

    if result["additional_cellular_outages"] != 0:
        raise ValueError("An additional cellular outage was introduced.")

    print("Building Greedy D2D Allocation")
    print("Protected cellular links: " + ", ".join(sorted(protected)))
    print("All four cellular transmissions remain active.")
    print()
    print("Link           RB   Power(dBm)   Eq. SINR(dB)   Rate(Mbit/s) Outage")
    print("------------------------------------------------------------------")

    for row in rows:
        print(
            f"{row['link']:<14} {row['rb']:>2} "
            f"{row['tx_power_dbm']:>12.1f} "
            f"{row['rate_equivalent_sinr_db']:>13.6f} "
            f"{row['ideal_rate_mbps']:>14.6f} "
            f"{str(row['sinr_outage']):>6}"
        )

    print()
    print(f"Admitted D2D pairs: {admitted} / {len(decisions)}")
    print(f"Unscheduled D2D pairs: {result['unscheduled_d2d_pairs']}")
    print(
        "Pre-existing cellular outages: "
        f"{result['pre_existing_cellular_outages']}"
    )
    print(
        "Additional cellular outages: "
        f"{result['additional_cellular_outages']}"
    )
    print(
        "Total cellular outage percentage: "
        f"{result['cellular_outage_percent']:.2f}%"
    )
    print(
        "Cellular ideal rate: "
        f"{result['cellular_ideal_rate_mbps']:.6f} Mbit/s"
    )
    print(
        "D2D ideal rate: "
        f"{result['d2d_ideal_rate_mbps']:.6f} Mbit/s"
    )
    print(
        "Network ideal rate: "
        f"{result['network_ideal_rate_mbps']:.6f} Mbit/s"
    )

    save_csv(root / "Results" / "building_greedy_links.csv", rows)
    save_csv(root / "Results" / "building_greedy_subcarriers.csv", details)
    save_csv(root / "Results" / "building_greedy_decisions.csv", decisions)
    save_csv(root / "Results" / "building_greedy_summary.csv", [result])

    print()
    print("Saved baseline comparison passed.")
    print("Final protected-link constraints passed.")
    print("Four result CSV files were saved.")
    print("Single topology; fixed D2D processing order.")


if __name__ == "__main__":
    main()
