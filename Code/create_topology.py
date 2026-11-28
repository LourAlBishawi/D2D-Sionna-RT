import csv
import json
import random
from math import hypot
from pathlib import Path

import numpy as np

from evaluation_simulator import EvaluationSimulator
from gym_d2d.path_loss import LogDistancePathLoss
from noise_model import set_noise


def main():
    root = Path(__file__).resolve().parent.parent
    config_path = root / "Configs" / "scenario_initial.json"

    with config_path.open(encoding="utf-8") as file:
        settings = json.load(file)

    config = settings["simulator"].copy()
    exp = settings["experiment"]

    if exp["initial_path_loss_model"] != "LogDistancePathLoss":
        raise ValueError("This script requires LogDistancePathLoss.")

    if exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    seed = exp["initial_seed"]
    random.seed(seed)
    np.random.seed(seed)

    sim = EvaluationSimulator(
        config,
        threshold_db=exp["cue_sinr_threshold_db"]
    )

    sim.path_loss = LogDistancePathLoss(
        config["carrier_freq_GHz"],
        ple=exp["initial_path_loss_exponent"]
    )

    set_noise(sim)
    sim.reset()

    devices = {}
    rows = []

    for device in sim.devices.values():
        x, y = device.position.as_tuple()

        if hypot(x, y) > config["cell_radius_m"] + 1e-6:
            raise ValueError(f"Device outside cell: {device.id}")

        devices[str(device.id)] = {
            "position": [float(x), float(y)],
            "config": dict(device.config)
        }

        rows.append({
            "device_id": str(device.id),
            "x_m": float(x),
            "y_m": float(y)
        })

    expected = 1 + config["num_cues"] + 2 * config["num_due_pairs"]

    if len(devices) != expected:
        raise ValueError("Unexpected number of devices.")

    print("------------------------------------------------------------")
    print("Initial Network Topology")
    print("------------------------------------------------------------")
    print(f"Random seed: {seed}")
    print(f"Total devices: {len(devices)}")
    print()
    print("D2D pair             Distance (m)")
    print("---------------------------------")

    for tx, rx in sim.devices.dues.values():
        distance = tx.position.distance(rx.position)

        if distance <= 0 or distance > config["d2d_radius_m"] + 1e-6:
            raise ValueError(f"Invalid D2D distance: {tx.id}:{rx.id}")

        print(f"{tx.id}:{rx.id:<12} {distance:>10.4f}")

    device_path = root / "Configs" / "topology_seed_42.json"
    position_path = root / "Results" / "topology_seed_42.csv"

    with device_path.open("w", encoding="utf-8") as file:
        json.dump(devices, file, indent=4, allow_nan=False)

    with position_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["device_id", "x_m", "y_m"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Topology checks passed.")
    print(f"Device configuration saved to: {device_path}")
    print(f"Device positions saved to: {position_path}")


if __name__ == "__main__":
    main()
