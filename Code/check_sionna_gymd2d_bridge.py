import csv
import json
from math import isfinite
from pathlib import Path

from evaluation_simulator import EvaluationSimulator
from gym_d2d.actions import Action, Actions
from gym_d2d.link_type import LinkType
from noise_model import set_noise
from radio_metrics import calc_metrics
from table_path_loss import TablePathLoss


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    with (root / "Results" / "initial_greedy.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        original_rows = list(csv.DictReader(file))

    if not original_rows:
        raise ValueError("The saved allocation is empty.")

    if settings["experiment"]["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    config = settings["simulator"].copy()
    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

    sim = EvaluationSimulator(config)
    set_noise(sim)
    sim.reset()

    sim.path_loss = TablePathLoss(
        config["carrier_freq_GHz"],
        root / "Results" / "sionna_los_channels_seed_42.csv"
    )

    actions = Actions()

    for row in original_rows:
        tx_id, rx_id = row["link"].split(":")
        tx = sim.devices[tx_id]
        rx = sim.devices[rx_id]

        if row["link_type"] == "Cellular":
            link_type = LinkType.UPLINK
        elif row["link_type"] == "D2D":
            link_type = LinkType.SIDELINK
        else:
            raise ValueError("Unexpected link type.")

        actions[(tx.id, rx.id)] = Action(
            tx, rx, link_type,
            int(row["rb"]),
            float(row["tx_power_dbm"])
        )

    state = sim.step(actions)
    results = []
    passed = True

    print("Sionna RT to GymD2D Integration Check")
    print("Replaying the saved greedy allocation.")
    print()
    print("Link             Original SINR   Sionna SINR   Difference(dB)")
    print("-------------------------------------------------------------")

    for row in original_rows:
        tx_id, rx_id = row["link"].split(":")
        ids = (sim.devices[tx_id].id, sim.devices[rx_id].id)

        original_sinr = float(row["sinr_db"])
        new_sinr = state["sinrs_db"][ids]
        threshold = float(row["sinr_threshold_db"])

        metrics = calc_metrics(
            new_sinr,
            float(row["bandwidth_hz"]),
            threshold
        )

        sinr_error = new_sinr - original_sinr
        rate_error = (
            metrics["ideal_rate_mbps"]
            - float(row["ideal_rate_mbps"])
        )

        original_outage = row["sinr_outage"] == "True"
        same_outage = metrics["sinr_outage"] == original_outage

        link_passed = (
            isfinite(sinr_error)
            and isfinite(rate_error)
            and abs(sinr_error) <= 0.001
            and abs(rate_error) <= 0.0001
            and same_outage
        )

        passed = passed and link_passed

        results.append({
            "link": row["link"],
            "original_sinr_db": original_sinr,
            "sionna_sinr_db": new_sinr,
            "sinr_error_db": sinr_error,
            "original_ideal_rate_mbps": float(row["ideal_rate_mbps"]),
            "sionna_ideal_rate_mbps": metrics["ideal_rate_mbps"],
            "rate_error_mbps": rate_error,
            "outage_matches": same_outage,
            "passed": link_passed
        })

        print(
            f"{row['link']:<16} "
            f"{original_sinr:>13.6f} "
            f"{new_sinr:>13.6f} "
            f"{sinr_error:>16.8f}"
        )

    target = root / "Results" / "sionna_gymd2d_bridge_check.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print()
    print(f"Comparison saved to: {target}")

    if not passed:
        raise RuntimeError("At least one integration comparison failed.")

    print("All saved-allocation integration checks passed.")


if __name__ == "__main__":
    main()
