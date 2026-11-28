import csv
import json
import random
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from corrected_simulator import CorrectedSimulator
from noise_model import set_noise


def check_geometry(sim, buildings, height):
    radius = sim.config.cell_radius_m
    pair_radius = sim.config.d2d_radius_m

    for device in sim.devices.values():
        x, y = device.position.as_tuple()

        if not isfinite(x) or not isfinite(y):
            return False, "Non-finite device position"

        if hypot(x, y) > radius + 1e-6:
            return False, "Device outside study area"

        for building in buildings:
            inside = (
                building["x_min"] <= x <= building["x_max"]
                and building["y_min"] <= y <= building["y_max"]
                and 0 <= height <= building["height_m"]
            )

            if inside:
                return False, "Device inside or on a building"

    for tx, rx in sim.devices.dues.values():
        distance = tx.position.distance(rx.position)

        if not isfinite(distance):
            return False, "Non-finite D2D distance"

        if distance <= 0 or distance > pair_radius + 1e-6:
            return False, "Invalid D2D distance"

    return True, "Geometry accepted"


def save_topology(sim, config_path, position_path):
    devices = {}
    rows = []

    for device in sim.devices.values():
        x, y = device.position.as_tuple()

        devices[str(device.id)] = {
            "position": [float(x), float(y)],
            "config": dict(device.config)
        }

        rows.append({
            "device_id": str(device.id),
            "x_m": float(x),
            "y_m": float(y)
        })

    expected = (
        1 + sim.config.num_cues
        + 2 * sim.config.num_due_pairs
    )

    if len(devices) != expected:
        raise ValueError("Unexpected number of devices.")

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(devices, file, indent=4, allow_nan=False)

    with position_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    with (root / "Configs" / "buildings_initial.json").open(
        encoding="utf-8"
    ) as file:
        layout = json.load(file)

    seeds = [43, 44, 45, 46, 47]
    max_attempts = 100000

    config = settings["simulator"].copy()
    config.pop("device_config_file", None)

    if settings["experiment"]["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    buildings = layout["buildings"]
    height = float(layout["common_device_height_m"])

    if not isfinite(height) or height <= 0:
        raise ValueError("Invalid common device height.")

    for building in buildings:
        if not (
            building["x_min"] < building["x_max"]
            and building["y_min"] < building["y_max"]
            and building["height_m"] > 0
        ):
            raise ValueError("Invalid building geometry.")

    metadata_path = root / "Configs" / "multiple_topologies.json"

    targets = [metadata_path]

    for seed in seeds:
        targets.append(root / "Configs" / f"topology_seed_{seed}.json")
        targets.append(root / "Results" / f"topology_seed_{seed}.csv")

    for path in targets:
        if path.exists():
            raise SystemExit(f"Output already exists: {path}")

    accepted = []

    print("Additional Building-Scene Topologies")
    print("Seeds: 43, 44, 45, 46, 47")
    print("Whole layouts are resampled until geometry is valid.")
    print("No coverage or rate-based selection is performed.")
    print()
    print("Seed   Attempts   Devices   Min D2D(m)   Max D2D(m)")
    print("---------------------------------------------------")

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)

        sim = CorrectedSimulator(config.copy())
        set_noise(sim)

        rejected = {}

        for attempt in range(1, max_attempts + 1):
            sim.reset()

            valid, reason = check_geometry(
                sim, buildings, height
            )

            if valid:
                break

            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            raise RuntimeError(
                f"No valid layout found for seed {seed}."
            )

        distances = [
            tx.position.distance(rx.position)
            for tx, rx in sim.devices.dues.values()
        ]

        config_path = root / "Configs" / f"topology_seed_{seed}.json"
        position_path = root / "Results" / f"topology_seed_{seed}.csv"

        save_topology(sim, config_path, position_path)

        accepted.append({
            "seed": seed,
            "attempts": attempt,
            "rejected_layouts_by_first_failure": rejected,
            "topology_file": f"Configs/topology_seed_{seed}.json",
            "positions_file": f"Results/topology_seed_{seed}.csv",
            "minimum_d2d_distance_m": min(distances),
            "maximum_d2d_distance_m": max(distances)
        })

        print(
            f"{seed:>4} "
            f"{attempt:>10} "
            f"{len(list(sim.devices.values())):>9} "
            f"{min(distances):>12.4f} "
            f"{max(distances):>12.4f}"
        )

    metadata = {
        "seeds": seeds,
        "simulator_config": config,
        "reference_temperature_k": 290.0,
        "common_device_height_m": height,
        "buildings": buildings,
        "sampling_rule": (
            "Original GymD2D placement generator, conditioned on "
            "all devices being outside buildings and inside the study area"
        ),
        "selection_uses_channel_or_rate_results": False,
        "maximum_attempts_per_seed": max_attempts,
        "topologies": accepted
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, allow_nan=False)

    print()
    print("Five topology JSON files and five position CSV files saved.")
    print(f"Generation settings saved to: {metadata_path}")
    print("All geometry checks passed.")
    print("Seed-42 files were retained.")
    print("Propagation channels have not been computed for these layouts.")


if __name__ == "__main__":
    main()
