import csv
import json
import sys
from pathlib import Path

import numpy as np

from build_sionna_scene import build_scene
from sionna.rt import PlanarArray, Transmitter, Receiver, PathSolver
import mitsuba as mi



def geometric_los(start_xy, end_xy, height, buildings):
    start = [*start_xy, height]
    end = [*end_xy, height]

    for building in buildings:
        lower = [building["x_min"], building["y_min"], 0.0]
        upper = [
            building["x_max"],
            building["y_max"],
            building["height_m"]
        ]

        entry = 0.0
        leave = 1.0
        intersects = True

        for axis in range(3):
            direction = end[axis] - start[axis]

            if abs(direction) < 1e-12:
                if not lower[axis] <= start[axis] <= upper[axis]:
                    intersects = False
                    break
            else:
                first = (lower[axis] - start[axis]) / direction
                second = (upper[axis] - start[axis]) / direction

                entry = max(entry, min(first, second))
                leave = min(leave, max(first, second))

                if entry > leave:
                    intersects = False
                    break

        if intersects:
            return False

    return True


def main():
    root = Path(__file__).resolve().parent.parent

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python script.py <topology_seed>")

    topology_seed = int(sys.argv[1])

    if topology_seed not in [43, 44, 45, 46, 47]:
        raise ValueError("Expected a topology seed from 43 to 47.")

    print(f"Topology seed: {topology_seed}", flush=True)

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    with (root / "Configs" / "buildings_initial.json").open(
        encoding="utf-8"
    ) as file:
        layout = json.load(file)

    with (root / "Configs" / f"topology_seed_{topology_seed}.json").open(
        encoding="utf-8"
    ) as file:
        devices = json.load(file)

    direct_links = {}

    for tx_id, tx_data in devices.items():
        for rx_id, rx_data in devices.items():
            direct_links[(tx_id, rx_id)] = geometric_los(
                tx_data["position"],
                rx_data["position"],
                layout["common_device_height_m"],
                layout["buildings"]
            )

    config = settings["simulator"]
    height = layout["common_device_height_m"]

    tx_ids = [
        f"cue{i:02d}" for i in range(config["num_cues"])
    ]
    rx_ids = ["mbs"]

    for i in range(config["num_due_pairs"]):
        tx_ids.append(f"due{2 * i:02d}")
        rx_ids.append(f"due{2 * i + 1:02d}")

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
        x, y = devices[device_id]["position"]
        scene.add(Transmitter(
            name=device_id,
            position=mi.Point3f(x, y, height)
        ))

    for device_id in rx_ids:
        x, y = devices[device_id]["position"]
        scene.add(Receiver(
            name=device_id,
            position=mi.Point3f(x, y, height)
        ))

    solver_config = {
        "max_depth": 2,
        "los": True,
        "specular_reflection": True,
        "diffuse_reflection": False,
        "refraction": False,
        "diffraction": False,
        "synthetic_array": True,
        "samples_per_src": 100000,
        "max_num_paths_per_src": 10000,
        "seed": 42
    }

    config_path = root / "Configs" / f"reflection_solver_seed_{topology_seed}.json"

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(solver_config, file, indent=4)

    print("Computing LoS and specular-reflection paths...", flush=True)

    solver = PathSolver(deterministic=True)
    paths = solver(scene, **solver_config)

    valid = np.asarray(paths.valid, dtype=bool)

    if valid.ndim == 5:
        if valid.shape[1] != 1 or valid.shape[3] != 1:
            raise RuntimeError("Expected single-antenna devices.")

        valid = valid[:, 0, :, 0, :]

    if valid.ndim != 3:
        raise RuntimeError("Unexpected validity-array dimensions.")

    if valid.shape[:2] != (len(rx_ids), len(tx_ids)):
        raise RuntimeError("Unexpected receiver or transmitter count.")

    raw_path = root / "Results" / f"building_reflection_paths_seed_{topology_seed}.npz"

    np.savez_compressed(
        raw_path,
        a_real=np.asarray(paths.a[0]),
        a_imag=np.asarray(paths.a[1]),
        tau_s=np.asarray(paths.tau),
        valid=valid,
        tx_ids=np.asarray(tx_ids),
        rx_ids=np.asarray(rx_ids),
        frequency_hz=config["carrier_freq_GHz"] * 1e9
    )

    rows = []
    recovered = 0
    no_path = 0

    for rx_index, rx_id in enumerate(rx_ids):
        for tx_index, tx_id in enumerate(tx_ids):
            count = int(np.count_nonzero(valid[rx_index, tx_index]))
            direct = direct_links[(tx_id, rx_id)]
            found_indirect = not direct and count > 0

            recovered += int(found_indirect)
            no_path += int(count == 0)

            rows.append({
                "tx_id": tx_id,
                "rx_id": rx_id,
                "geometric_direct_los": direct,
                "valid_path_count": count,
                "indirect_path_found_for_blocked_link": found_indirect,
                "no_path_found": count == 0
            })

    target = root / "Results" / f"building_reflection_summary_seed_{topology_seed}.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Cellular links")
    print("Link                 Geom. LoS    Valid paths")
    print("---------------------------------------------")

    for row in rows:
        if row["tx_id"].startswith("cue") and row["rx_id"] == "mbs":
            link = f"{row['tx_id']}:{row['rx_id']}"
            print(
                f"{link:<21}"
                f"{str(row['geometric_direct_los']):<13}"
                f"{row['valid_path_count']}"
            )

    print()
    print(f"Checked links: {len(rows)}")
    print(f"Blocked links with an indirect path found: {recovered}")
    print(f"Links with no path found: {no_path}")
    print(f"Raw paths saved to: {raw_path}")
    print(f"Summary saved to: {target}")
    print("100,000-sample reflection run completed.")
    print("Path-search convergence has not been established.")


if __name__ == "__main__":
    main()
