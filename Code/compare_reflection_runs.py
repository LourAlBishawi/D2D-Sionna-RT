import csv
from math import log10
from pathlib import Path

import numpy as np


def load_channels(path):
    with np.load(path, allow_pickle=False) as data:
        real = data["a_real"].astype(np.float64)
        imag = data["a_imag"].astype(np.float64)
        delay = data["tau_s"].astype(np.float64)
        valid = data["valid"].astype(bool)

        tx_ids = data["tx_ids"].tolist()
        rx_ids = data["rx_ids"].tolist()
        frequency = float(data["frequency_hz"].item())

    if real.ndim == 5:
        if real.shape[1] != 1 or real.shape[3] != 1:
            raise ValueError("Expected single-antenna coefficients.")

        real = real[:, 0, :, 0, :]
        imag = imag[:, 0, :, 0, :]

    if delay.ndim == 5:
        if delay.shape[1] != 1 or delay.shape[3] != 1:
            raise ValueError("Expected single-antenna delays.")

        delay = delay[:, 0, :, 0, :]

    if not (real.shape == imag.shape == delay.shape == valid.shape):
        raise ValueError("Saved channel-array shapes do not match.")

    if valid.shape[:2] != (len(rx_ids), len(tx_ids)):
        raise ValueError("Device lists do not match channel dimensions.")

    channels = {}

    for r, rx_id in enumerate(rx_ids):
        for t, tx_id in enumerate(tx_ids):
            mask = valid[r, t]
            a = real[r, t, mask] + 1j * imag[r, t, mask]
            tau = delay[r, t, mask]

            if not np.all(np.isfinite(a)) or not np.all(np.isfinite(tau)):
                raise ValueError("Non-finite values in valid paths.")

            path_power = float(np.sum(np.abs(a) ** 2))

            phase_cycles = np.remainder(frequency * tau, 1.0)
            h = np.sum(a * np.exp(-2j * np.pi * phase_cycles))
            coherent_gain = float(np.abs(h) ** 2)

            channels[(tx_id, rx_id)] = {
                "count": int(np.count_nonzero(mask)),
                "path_power": path_power,
                "coherent_gain": coherent_gain
            }

    return frequency, channels


def difference_db(first, second):
    if first > 0 and second > 0:
        return 10 * (log10(second) - log10(first))

    return ""


def main():
    root = Path(__file__).resolve().parent.parent

    freq_a, first = load_channels(
        root / "Results" / "building_reflection_paths_initial.npz"
    )
    freq_b, second = load_channels(
        root / "Results" / "building_reflection_paths_100k.npz"
    )

    if freq_a != freq_b or first.keys() != second.keys():
        raise ValueError("Runs use different frequencies or link sets.")

    rows = []

    for ids in first:
        a = first[ids]
        b = second[ids]

        rows.append({
            "tx_id": ids[0],
            "rx_id": ids[1],
            "paths_10k": a["count"],
            "paths_100k": b["count"],
            "path_count_changed": a["count"] != b["count"],
            "path_availability_changed": (
                (a["count"] > 0) != (b["count"] > 0)
            ),
            "path_power_10k": a["path_power"],
            "path_power_100k": b["path_power"],
            "path_power_difference_db": difference_db(
                a["path_power"], b["path_power"]
            ),
            "carrier_gain_10k": a["coherent_gain"],
            "carrier_gain_100k": b["coherent_gain"],
            "carrier_gain_difference_db": difference_db(
                a["coherent_gain"], b["coherent_gain"]
            )
        })

    target = root / "Results" / "reflection_sampling_comparison.csv"

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Reflection Sampling Comparison: 10k versus 100k")
    print(f"Compared links: {len(rows)}")
    print(
        "Links with changed path counts:",
        sum(row["path_count_changed"] for row in rows)
    )
    print(
        "Links with changed path availability:",
        sum(row["path_availability_changed"] for row in rows)
    )

    for field in [
        "path_power_difference_db",
        "carrier_gain_difference_db"
    ]:
        differences = [
            abs(row[field]) for row in rows if row[field] != ""
        ]

        if differences:
            print(f"Maximum absolute {field}: {max(differences):.8f}")

    print()
    print("Blocked cellular link: cue02:mbs")
    print(f"10k paths: {first[('cue02', 'mbs')]['count']}")
    print(f"100k paths: {second[('cue02', 'mbs')]['count']}")
    print(f"Comparison saved to: {target}")
    print("Zero-gain cases have blank dB-difference fields.")
    print("This comparison does not prove exhaustive path discovery.")


if __name__ == "__main__":
    main()
