import csv
import json
from pathlib import Path

import numpy as np

from build_sionna_scene import build_scene
from sionna.rt import PlanarArray, Transmitter, Receiver, PathSolver
import mitsuba as mi


def intersects_box(start, end, building):
    lower = [
        building["x_min"],
        building["y_min"],
        0.0
    ]
    upper = [
        building["x_max"],
        building["y_max"],
        building["height_m"]
    ]

    entry = 0.0
    exit_point = 1.0

    for axis in range(3):
        direction = end[axis] - start[axis]

        if abs(direction) < 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
        else:
            first = (lower[axis] - start[axis]) / direction
            second = (upper[axis] - start[axis]) / direction

            entry = max(entry, min(first, second))
            exit_point = min(exit_point, max(first, second))

            if entry > exit_point:
                return False

    return True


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

    with (root / layout["topology_file"]).open(
        encoding="utf-8"
    ) as file:
        devices = json.load(file)

    config = settings["simulator"]
    height = layout["common_device_height_m"]

    tx_ids = [
        f"cue{i:02d}" for i in range(config["num_cues"])
    ]
    rx_ids = ["mbs"]

    for i in range(config["num_due_pairs"]):
        tx_ids.append(f"due{2 * i:02d}")
        rx_ids.append(f"due{2 * i + 1:02d}")

    positions = {}

    for device_id in tx_ids + rx_ids:
        x, y = devices[device_id]["position"]
        positions[device_id] = [x, y, height]

    scene = build_scene()

    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1,
        pattern="iso", polarization="V"
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1,
        pattern="iso", polarization="V"
    )

    for device_id in tx_ids:
        scene.add(Transmitter(
            name=device_id,
            position=mi.Point3f(*positions[device_id])
        ))

    for device_id in rx_ids:
        scene.add(Receiver(
            name=device_id,
            position=mi.Point3f(*positions[device_id])
        ))

    solver = PathSolver()

    paths = solver(
        scene,
        max_depth=0,
        los=True,
        specular_reflection=False,
        diffuse_reflection=False,
        refraction=False,
        diffraction=False,
        synthetic_array=True,
        samples_per_src=1,
        max_num_paths_per_src=100,
        seed=42
    )

    valid = np.asarray(paths.valid, dtype=bool)
    expected = (len(rx_ids), 1, len(tx_ids), 1)

    print(f"Path-validity shape: {valid.shape}")

    if valid.ndim == 3:
        if valid.shape[:2] != (len(rx_ids), len(tx_ids)):
            raise RuntimeError("Unexpected receiver or transmitter count.")
    elif valid.ndim == 5:
        if valid.shape[:4] != expected:
            raise RuntimeError("Unexpected single-antenna dimensions.")

        valid = valid[:, 0, :, 0, :]
    else:
        raise RuntimeError("Unexpected path-validity dimensions.")

    print(f"Normalized validity shape: {valid.shape}")

    rows = []

    for rx_index, rx_id in enumerate(rx_ids):
        for tx_index, tx_id in enumerate(tx_ids):
            blockers = []

            for building in layout["buildings"]:
                if intersects_box(
                    positions[tx_id],
                    positions[rx_id],
                    building
                ):
                    blockers.append(building["id"])

            geometric_los = len(blockers) == 0
            sionna_los = bool(
                np.any(valid[rx_index, tx_index, :])
            )

            rows.append({
                "tx_id": tx_id,
                "rx_id": rx_id,
                "geometric_los": geometric_los,
                "sionna_los": sionna_los,
                "blocking_buildings": ";".join(blockers),
                "matches": geometric_los == sionna_los
            })

    target = root / "Results" / "building_los_visibility.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    visible = sum(row["sionna_los"] for row in rows)
    mismatches = sum(not row["matches"] for row in rows)

    desired = {
        (f"cue{i:02d}", "mbs")
        for i in range(config["num_cues"])
    }

    for i in range(config["num_due_pairs"]):
        desired.add((f"due{2 * i:02d}", f"due{2 * i + 1:02d}"))

    print()
    print("Desired-link visibility")
    print("Link                 Sionna LoS   Blocking buildings")
    print("----------------------------------------------------")

    for row in rows:
        ids = (row["tx_id"], row["rx_id"])

        if ids in desired:
            link = ":".join(ids)
            blockers = row["blocking_buildings"] or "None"
            print(
                f"{link:<21}"
                f"{str(row['sionna_los']):<13}"
                f"{blockers}"
            )

    print()
    print(f"Total checked links: {len(rows)}")
    print(f"Visible direct links: {visible}")
    print(f"Blocked direct links: {len(rows) - visible}")
    print(f"Geometry mismatches: {mismatches}")
    print(f"Results saved to: {target}")

    if mismatches:
        raise RuntimeError("Sionna and geometric visibility disagree.")

    print("All direct-path visibility checks passed.")


if __name__ == "__main__":
    main()
