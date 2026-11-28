import csv
import json
import random
from math import isclose, log10, log2
from pathlib import Path

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType

from run_building_cellular_baseline import (
    evaluate_link,
    load_channels,
    save_csv
)


def received_mw(action, receiver, channels, sc, num_sc):
    key = (
        str(action.tx.id),
        str(receiver.id),
        action.rb,
        sc
    )

    if key not in channels:
        raise ValueError(f"Missing interference channel: {key}")

    power_sc_dbm = action.tx_pwr_dBm - 10 * log10(num_sc)

    level_dbm = receiver.rx_signal_level_dBm(
        action.tx.eirp_dBm(power_sc_dbm), 0.0
    )

    return 10 ** (level_dbm / 10) * channels[key]


def evaluate_actions(actions, channels, config, exp, case):
    num_sc = config["num_subcarriers"]
    spacing_hz = config["subcarrier_spacing_kHz"] * 1000
    bandwidth_hz = num_sc * spacing_hz

    rows = []
    details = []

    for ids, action in actions.items():
        is_due = action.link_type == LinkType.SIDELINK

        if is_due:
            link_type = "D2D"
            threshold = exp["due_sinr_threshold_db"]
        else:
            link_type = "Cellular"
            threshold = exp["cue_sinr_threshold_db"]

        summary, link_details = evaluate_link(
            action, channels, num_sc, spacing_hz, threshold
        )

        rate_bps = 0.0

        for item in link_details:
            sc = item["subcarrier"]
            interference_mw = 0.0

            for other_ids, other in actions.items():
                if other_ids == ids or other.rb != action.rb:
                    continue

                interference_mw += received_mw(
                    other, action.rx, channels, sc, num_sc
                )

            denominator = (
                item["receiver_noise_mw"] + interference_mw
            )

            sinr_linear = item["received_signal_mw"] / denominator
            sc_rate_bps = spacing_hz * log2(1 + sinr_linear)
            rate_bps += sc_rate_bps

            item["case"] = case
            item["interference_mw"] = interference_mw
            item["sinr_linear"] = sinr_linear
            item["ideal_rate_bps"] = sc_rate_bps
            details.append(item)

        equivalent_linear = 2 ** (rate_bps / bandwidth_hz) - 1
        equivalent_db = float("-inf")

        if equivalent_linear > 0:
            equivalent_db = 10 * log10(equivalent_linear)

        summary["case"] = case
        summary["link_type"] = link_type
        summary["rate_equivalent_sinr_db"] = equivalent_db
        summary["ideal_rate_mbps"] = rate_bps / 1000000
        summary["sinr_outage"] = equivalent_db < threshold

        rows.append(summary)

    return rows, details


def summarize(rows, base_rows, case):
    cellular = []
    dues = []

    baseline_outages = {
        row["link"]: row["sinr_outage"] for row in base_rows
    }

    for row in rows:
        if row["link_type"] == "Cellular":
            cellular.append(row)
        else:
            dues.append(row)

    additional = 0

    for row in cellular:
        if row["sinr_outage"] and not baseline_outages[row["link"]]:
            additional += 1

    cue_rate = sum(row["ideal_rate_mbps"] for row in cellular)
    due_rate = sum(row["ideal_rate_mbps"] for row in dues)
    cue_outages = sum(row["sinr_outage"] for row in cellular)

    return {
        "case": case,
        "cellular_links": len(cellular),
        "active_d2d_pairs": len(dues),
        "pre_existing_cellular_outages": sum(baseline_outages.values()),
        "total_cellular_outages": cue_outages,
        "additional_cellular_outages": additional,
        "cellular_outage_percent": 100 * cue_outages / len(cellular),
        "d2d_outage_links": sum(row["sinr_outage"] for row in dues),
        "cellular_ideal_rate_mbps": cue_rate,
        "d2d_ideal_rate_mbps": due_rate,
        "network_ideal_rate_mbps": cue_rate + due_rate
    }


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

    due_power_dbm = 10.0

    if due_power_dbm not in exp["due_power_levels_dbm"]:
        raise ValueError("D2D baseline power is not an allowed level.")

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

    base_rows, base_details = evaluate_actions(
        cue_actions, channels, config, exp, "CellularOnly"
    )

    with (root / "Results" / "building_cellular_baseline.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        saved = {
            row["link"]: row for row in csv.DictReader(file)
        }

    if set(saved) != {row["link"] for row in base_rows}:
        raise ValueError("Saved baseline link IDs do not match.")

    for row in base_rows:
        old = saved[row["link"]]

        if not isclose(
            row["ideal_rate_mbps"],
            float(old["ideal_rate_mbps"]),
            rel_tol=1e-9,
            abs_tol=1e-12
        ):
            raise ValueError("Saved baseline rate does not match.")

        if row["sinr_outage"] != (old["sinr_outage"] == "True"):
            raise ValueError("Saved baseline outage does not match.")

    reuse_actions = dict(cue_actions)
    rng = random.Random(exp["initial_seed"])

    for ids in sorted(sim.devices.dues):
        tx, rx = sim.devices.dues[ids]
        rb = rng.randrange(config["num_rbs"])

        reuse_actions[ids] = Action(
            tx, rx, LinkType.SIDELINK, rb, due_power_dbm
        )

    reuse_rows, reuse_details = evaluate_actions(
        reuse_actions, channels, config, exp, "RandomReuse"
    )

    base_rates = {
        row["link"]: row["ideal_rate_mbps"] for row in base_rows
    }

    for row in reuse_rows:
        if row["link_type"] == "Cellular":
            if row["ideal_rate_mbps"] > base_rates[row["link"]] + 1e-9:
                raise ValueError("Unexpected cellular rate increase.")

    print("Building Random D2D Reuse")
    print(f"Allocation seed: {exp['initial_seed']}")
    print(f"D2D transmit power per RB: {due_power_dbm:.1f} dBm")
    print("All four cellular transmissions remain active.")
    print()
    print("Link           RB   Eq. SINR(dB)   Rate(Mbit/s)   Outage")
    print("--------------------------------------------------------")

    for row in reuse_rows:
        print(
            f"{row['link']:<14} {row['rb']:>2} "
            f"{row['rate_equivalent_sinr_db']:>13.6f} "
            f"{row['ideal_rate_mbps']:>14.6f} "
            f"{str(row['sinr_outage']):>8}"
        )

    summaries = [
        summarize(base_rows, base_rows, "CellularOnly"),
        summarize(reuse_rows, base_rows, "RandomReuse")
    ]

    result = summaries[1]

    print()
    print(f"Active D2D pairs: {result['active_d2d_pairs']}")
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
    print(f"D2D links below threshold: {result['d2d_outage_links']}")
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

    save_csv(
        root / "Results" / "building_random_reuse_links.csv",
        base_rows + reuse_rows
    )

    save_csv(
        root / "Results" / "building_random_reuse_subcarriers.csv",
        base_details + reuse_details
    )

    save_csv(
        root / "Results" / "building_random_reuse_summary.csv",
        summaries
    )

    print()
    print("Saved cellular baseline comparison passed.")
    print("Cellular rate consistency check passed.")
    print("Three result CSV files were saved.")
    print("Single topology; one random allocation.")


if __name__ == "__main__":
    main()
