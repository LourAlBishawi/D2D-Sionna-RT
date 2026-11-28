import csv
import json
from math import hypot, log10, pi
from pathlib import Path

import numpy as np
from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    Receiver,
    PathSolver
)
import mitsuba as mi


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    with (root / "Configs" / "topology_seed_42.json").open(
        encoding="utf-8"
    ) as file:
        devices = json.load(file)

    config = settings["simulator"]
    frequency_hz = config["carrier_freq_GHz"] * 1e9
    height_m = 1.5
    speed_mps = 299792458.0

    tx_ids = [
        f"cue{i:02d}" for i in range(config["num_cues"])
    ]
    rx_ids = ["mbs"]

    for i in range(config["num_due_pairs"]):
        tx_ids.append(f"due{2 * i:02d}")
        rx_ids.append(f"due{2 * i + 1:02d}")

    if not mi.variant().startswith("llvm"):
        raise RuntimeError("This experiment requires the LLVM backend.")

    scene = load_scene()
    scene.frequency = frequency_hz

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
            position=mi.Point3f(x, y, height_m)
        ))

    for device_id in rx_ids:
        x, y = devices[device_id]["position"]
        scene.add(Receiver(
            name=device_id,
            position=mi.Point3f(x, y, height_m)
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

    real = np.asarray(paths.a[0])
    imag = np.asarray(paths.a[1])
    delays = np.asarray(paths.tau)

    print(f"Channel coefficient shape: {real.shape}")
    print(f"Delay shape: {delays.shape}")

    expected = (len(rx_ids), 1, len(tx_ids), 1, 1)

    if real.shape != expected or imag.shape != expected:
        raise RuntimeError("Unexpected channel coefficient dimensions.")

    if delays.shape != (len(rx_ids), len(tx_ids), 1):
        raise RuntimeError("Unexpected delay dimensions.")

    rows = []

    for rx_index, rx_id in enumerate(rx_ids):
        rx_x, rx_y = devices[rx_id]["position"]

        for tx_index, tx_id in enumerate(tx_ids):
            tx_x, tx_y = devices[tx_id]["position"]
            distance = hypot(tx_x - rx_x, tx_y - rx_y)

            if distance <= 0:
                raise ValueError("Transmitter and receiver positions overlap.")

            a_real = float(real[rx_index, 0, tx_index, 0, 0])
            a_imag = float(imag[rx_index, 0, tx_index, 0, 0])
            gain = a_real ** 2 + a_imag ** 2

            if not np.isfinite(gain) or gain <= 0:
                raise RuntimeError(f"Invalid LoS gain: {tx_id}:{rx_id}")

            loss_db = -10 * log10(gain)
            reference_db = 20 * log10(
                4 * pi * distance * frequency_hz / speed_mps
            )

            rows.append({
                "tx_id": tx_id,
                "rx_id": rx_id,
                "frequency_hz": frequency_hz,
                "common_height_m": height_m,
                "distance_m": distance,
                "channel_power_gain": gain,
                "path_loss_db": loss_db,
                "delay_s": float(delays[rx_index, tx_index, 0]),
                "reference_path_loss_db": reference_db,
                "loss_error_db": loss_db - reference_db
            })

    target = root / "Results" / "sionna_los_channels_seed_42.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    max_error = max(abs(row["loss_error_db"]) for row in rows)

    print(f"Transmitters: {len(tx_ids)}")
    print(f"Receivers: {len(rx_ids)}")
    print(f"Exported links: {len(rows)}")
    print(f"Maximum path-loss error: {max_error:.8f} dB")
    print(f"Channels saved to: {target}")

    if max_error > 0.05:
        raise RuntimeError("At least one link exceeds the error tolerance.")

    print("All exported LoS path losses passed the reference check.")


if __name__ == "__main__":
    main()
