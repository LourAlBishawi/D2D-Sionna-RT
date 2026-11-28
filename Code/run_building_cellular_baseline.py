import csv
import json
from math import isclose, isfinite, log10, log2
from pathlib import Path

from corrected_simulator import CorrectedSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType
from noise_model import calc_noise


def load_channels(path, config):
    channels = {}

    num_rbs = config["num_rbs"]
    num_sc = config["num_subcarriers"]
    spacing_hz = config["subcarrier_spacing_kHz"] * 1000
    carrier_hz = config["carrier_freq_GHz"] * 1e9

    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rb = int(row["rb"])
            sc = int(row["subcarrier"])
            gain = float(row["channel_power_gain"])
            frequency = float(row["frequency_hz"])

            if not 0 <= rb < num_rbs or not 0 <= sc < num_sc:
                raise ValueError("Invalid resource-block or subcarrier index.")

            if not isfinite(gain) or gain < 0:
                raise ValueError("Channel gain must be finite and nonnegative.")

            index = rb * num_sc + sc
            offset = (index - (num_rbs * num_sc - 1) / 2) * spacing_hz

            if not isclose(
                frequency, carrier_hz + offset,
                rel_tol=0.0, abs_tol=0.1
            ):
                raise ValueError("Channel frequency does not match the grid.")

            key = (row["tx_id"], row["rx_id"], rb, sc)

            if key in channels:
                raise ValueError(f"Duplicate channel: {key}")

            channels[key] = gain

    return channels


def evaluate_link(action, channels, num_sc, spacing_hz, threshold_db):
    tx = action.tx
    rx = action.rx

    power_sc_dbm = action.tx_pwr_dBm - 10 * log10(num_sc)

    received_without_channel_dbm = rx.rx_signal_level_dBm(
        tx.eirp_dBm(power_sc_dbm), 0.0
    )

    received_scale_mw = 10 ** (received_without_channel_dbm / 10)

    noise_dbm = calc_noise(spacing_hz) + rx.noise_figure_dB
    noise_mw = 10 ** (noise_dbm / 10)

    details = []
    rate_bps = 0.0
    positive_channels = 0

    for sc in range(num_sc):
        key = (str(tx.id), str(rx.id), action.rb, sc)

        if key not in channels:
            raise ValueError(f"Missing channel: {key}")

        gain = channels[key]
        signal_mw = received_scale_mw * gain
        sinr_linear = signal_mw / noise_mw
        sc_rate_bps = spacing_hz * log2(1 + sinr_linear)

        if gain > 0:
            positive_channels += 1

        rate_bps += sc_rate_bps

        details.append({
            "link": f"{tx.id}:{rx.id}",
            "rb": action.rb,
            "subcarrier": sc,
            "tx_power_per_subcarrier_dbm": power_sc_dbm,
            "channel_power_gain": gain,
            "received_signal_mw": signal_mw,
            "receiver_noise_mw": noise_mw,
            "sinr_linear": sinr_linear,
            "ideal_rate_bps": sc_rate_bps
        })

    bandwidth_hz = num_sc * spacing_hz
    mean_se = rate_bps / bandwidth_hz
    equivalent_linear = 2 ** mean_se - 1

    equivalent_db = float("-inf")

    if equivalent_linear > 0:
        equivalent_db = 10 * log10(equivalent_linear)

    summary = {
        "case": "BuildingCellularOnly",
        "link": f"{tx.id}:{rx.id}",
        "rb": action.rb,
        "tx_power_dbm": action.tx_pwr_dBm,
        "bandwidth_hz": bandwidth_hz,
        "positive_gain_subcarriers": positive_channels,
        "rate_equivalent_sinr_db": equivalent_db,
        "ideal_rate_mbps": rate_bps / 1000000,
        "sinr_threshold_db": threshold_db,
        "sinr_outage": equivalent_db < threshold_db
    }

    return summary, details


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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

    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

    sim = CorrectedSimulator(config)
    sim.reset()

    source = root / "Results" / "building_subcarrier_gains_100k.csv"
    channels = load_channels(source, config)

    num_sc = config["num_subcarriers"]
    spacing_hz = config["subcarrier_spacing_kHz"] * 1000
    threshold_db = exp["cue_sinr_threshold_db"]

    summaries = []
    details = []
    bs = sim.devices["mbs"]

    print("Building Cellular-Only Baseline")
    print("Fixed topology: seed 42")
    print("No D2D transmissions; one cellular user per RB.")
    print("SINR metric: rate-equivalent SINR.")
    print()
    print("Link           RB   Eq. SINR(dB)   Rate(Mbit/s)   Outage")
    print("--------------------------------------------------------")

    for rb, cue_id in enumerate(sorted(sim.devices.cues)):
        cue = sim.devices.cues[cue_id]

        action = Action(
            cue, bs, LinkType.UPLINK,
            rb, exp["cue_tx_power_dbm"]
        )

        summary, link_details = evaluate_link(
            action, channels, num_sc, spacing_hz, threshold_db
        )

        summaries.append(summary)
        details.extend(link_details)

        print(
            f"{summary['link']:<14} {rb:>2} "
            f"{summary['rate_equivalent_sinr_db']:>13.6f} "
            f"{summary['ideal_rate_mbps']:>14.6f} "
            f"{str(summary['sinr_outage']):>8}"
        )

    summary_path = root / "Results" / "building_cellular_baseline.csv"
    detail_path = root / "Results" / "building_cellular_subcarriers.csv"

    save_csv(summary_path, summaries)
    save_csv(detail_path, details)

    outage_count = sum(row["sinr_outage"] for row in summaries)
    total_rate = sum(row["ideal_rate_mbps"] for row in summaries)

    print()
    print(f"Cellular links: {len(summaries)}")
    print(f"Links below threshold before D2D reuse: {outage_count}")
    print(f"Sum ideal Shannon rate: {total_rate:.6f} Mbit/s")
    print(f"Summary saved to: {summary_path}")
    print(f"Subcarrier details saved to: {detail_path}")
    print("Cellular-only baseline completed.")


if __name__ == "__main__":
    main()
