import csv
from math import isfinite, log10, pi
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
    if not mi.variant().startswith("llvm"):
        raise RuntimeError("This test requires the LLVM CPU backend.")

    root = Path(__file__).resolve().parent.parent
    frequency_hz = 2.1e9
    speed_mps = 299792458.0
    distances = [20.0, 40.0, 100.0]

    scene = load_scene()
    scene.frequency = frequency_hz

    scene.tx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    tx = Transmitter(
        name="tx",
        position=mi.Point3f(0.0, 0.0, 1.5)
    )

    rx = Receiver(
        name="rx",
        position=mi.Point3f(distances[0], 0.0, 1.5)
    )

    scene.add(tx)
    scene.add(rx)

    solver = PathSolver()
    rows = []

    print("Sionna RT Free-Space LoS Check")
    print(f"Backend: {mi.variant()}")
    print(f"Carrier frequency: {frequency_hz / 1e9:.2f} GHz")
    print()
    print("Distance(m)   RT loss(dB)   Reference(dB)   RT delay(ns)")
    print("--------------------------------------------------------")

    for distance in distances:
        rx.position = mi.Point3f(distance, 0.0, 1.5)

        paths = solver(
            scene,
            max_depth=0,
            los=True,
            specular_reflection=False,
            diffuse_reflection=False,
            refraction=False,
            diffraction=False,
            samples_per_src=1,
            max_num_paths_per_src=10,
            seed=42
        )

        real = np.asarray(paths.a[0]).reshape(-1)
        imag = np.asarray(paths.a[1]).reshape(-1)
        delays = np.asarray(paths.tau).reshape(-1)

        if real.size != 1 or imag.size != 1 or delays.size != 1:
            raise RuntimeError("Expected exactly one single-antenna LoS path.")

        gain = float(real[0]) ** 2 + float(imag[0]) ** 2

        if not isfinite(gain) or gain <= 0:
            raise RuntimeError("Invalid channel power gain.")

        loss_db = -10 * log10(gain)
        delay_s = float(delays[0])

        reference_loss_db = 20 * log10(
            4 * pi * distance * frequency_hz / speed_mps
        )
        reference_delay_s = distance / speed_mps

        rows.append({
            "distance_m": distance,
            "frequency_hz": frequency_hz,
            "channel_power_gain": gain,
            "rt_path_loss_db": loss_db,
            "reference_path_loss_db": reference_loss_db,
            "loss_error_db": loss_db - reference_loss_db,
            "rt_delay_s": delay_s,
            "reference_delay_s": reference_delay_s,
            "delay_error_ns": (delay_s - reference_delay_s) * 1e9
        })

        print(
            f"{distance:>11.1f} "
            f"{loss_db:>13.6f} "
            f"{reference_loss_db:>15.6f} "
            f"{delay_s * 1e9:>14.6f}"
        )

    target = root / "Results" / "sionna_los_validation.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Results saved to: {target}")

    for row in rows:
        if not isfinite(row["delay_error_ns"]):
            raise RuntimeError("Invalid propagation delay.")

        if abs(row["loss_error_db"]) > 0.05:
            raise RuntimeError("Path-loss error exceeds 0.05 dB.")

        if abs(row["delay_error_ns"]) > 0.01:
            raise RuntimeError("Delay error exceeds 0.01 ns.")

    print("All LoS reference checks passed.")


if __name__ == "__main__":
    main()
