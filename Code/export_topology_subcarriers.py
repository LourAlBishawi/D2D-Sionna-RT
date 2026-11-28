import csv
import json
import sys
from pathlib import Path

import numpy as np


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

    config = settings["simulator"]
    num_rbs = config["num_rbs"]
    num_sc = config["num_subcarriers"]
    spacing_hz = config["subcarrier_spacing_kHz"] * 1000
    frequency_hz = config["carrier_freq_GHz"] * 1e9

    source = root / "Results" / f"building_reflection_paths_seed_{topology_seed}.npz"

    with np.load(source, allow_pickle=False) as data:
        real = data["a_real"].astype(np.float64)
        imag = data["a_imag"].astype(np.float64)
        delays = data["tau_s"].astype(np.float64)
        valid = data["valid"].astype(bool)
        tx_ids = data["tx_ids"].tolist()
        rx_ids = data["rx_ids"].tolist()
        saved_frequency = float(data["frequency_hz"].item())

    if saved_frequency != frequency_hz:
        raise ValueError("Carrier frequency does not match saved paths.")

    if real.ndim == 5:
        if real.shape[1] != 1 or real.shape[3] != 1:
            raise ValueError("Expected single-antenna coefficients.")

        real = real[:, 0, :, 0, :]
        imag = imag[:, 0, :, 0, :]

    if delays.ndim == 5:
        if delays.shape[1] != 1 or delays.shape[3] != 1:
            raise ValueError("Expected single-antenna delays.")

        delays = delays[:, 0, :, 0, :]

    if not (real.shape == imag.shape == delays.shape == valid.shape):
        raise ValueError("Channel-array shapes do not match.")

    if valid.shape[:2] != (len(rx_ids), len(tx_ids)):
        raise ValueError("Device lists do not match channel dimensions.")

    total_sc = num_rbs * num_sc

    offsets = (
        np.arange(total_sc, dtype=np.float64)
        - (total_sc - 1) / 2
    ) * spacing_hz

    frequencies = frequency_hz + offsets
    rows = []
    missing_links = 0

    for r, rx_id in enumerate(rx_ids):
        for t, tx_id in enumerate(tx_ids):
            mask = valid[r, t]
            coefficients = real[r, t, mask] + 1j * imag[r, t, mask]
            tau = delays[r, t, mask]
            path_count = int(np.count_nonzero(mask))

            if not np.all(np.isfinite(coefficients)):
                raise ValueError("Invalid channel coefficients.")

            if not np.all(np.isfinite(tau)):
                raise ValueError("Invalid path delays.")

            if path_count == 0:
                missing_links += 1

            for index, frequency in enumerate(frequencies):
                phase_cycles = np.remainder(frequency * tau, 1.0)

                response = np.sum(
                    coefficients * np.exp(-2j * np.pi * phase_cycles)
                )

                gain = float(np.abs(response) ** 2)

                if not np.isfinite(gain):
                    raise ValueError("Non-finite subcarrier gain.")

                rows.append({
                    "tx_id": tx_id,
                    "rx_id": rx_id,
                    "rb": index // num_sc,
                    "subcarrier": index % num_sc,
                    "frequency_hz": float(frequency),
                    "offset_hz": float(offsets[index]),
                    "channel_power_gain": gain,
                    "valid_path_count": path_count
                })

    target = root / "Results" / f"building_subcarrier_gains_seed_{topology_seed}.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "source_paths": source.name,
        "carrier_frequency_hz": frequency_hz,
        "num_rbs": num_rbs,
        "subcarriers_per_rb": num_sc,
        "subcarrier_spacing_hz": spacing_hz,
        "grid_definition": "Contiguous, centered, equally spaced subcarriers",
        "subcarrier_offsets_hz": offsets.tolist(),
        "assumption": "Path coefficients fixed at the carrier frequency; delay phase varies with frequency",
        "no_path_handling": "Zero channel power gain; no artificial floor"
    }

    with (root / "Configs" / f"building_frequency_grid_seed_{topology_seed}.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("Building Subcarrier Channel Export")
    print(f"Transmitter-receiver links: {len(tx_ids) * len(rx_ids)}")
    print(f"Resource blocks: {num_rbs}")
    print(f"Subcarriers per resource block: {num_sc}")
    print(f"Exported rows: {len(rows)}")
    print(f"Links with no discovered path: {missing_links}")
    print(f"Lowest offset: {offsets[0]:.1f} Hz")
    print(f"Highest offset: {offsets[-1]:.1f} Hz")
    print(f"Results saved to: {target}")
    print("Subcarrier export completed.")


if __name__ == "__main__":
    main()
