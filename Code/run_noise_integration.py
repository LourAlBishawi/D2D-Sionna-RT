import csv
from pathlib import Path

from check_radio_model import FixedPathLoss
from gym_d2d.actions import Action, Actions
from gym_d2d.link_type import LinkType

from evaluation_simulator import EvaluationSimulator
from noise_model import set_noise


def run_case(sim, name, due_rb):
    bs = sim.devices["mbs"]
    cue = sim.devices["cue00"]
    tx = sim.devices["due00"]
    rx = sim.devices["due01"]

    actions = Actions({
        (cue.id, bs.id): Action(
            cue, bs, LinkType.UPLINK, 0, 10
        ),
        (tx.id, rx.id): Action(
            tx, rx, LinkType.SIDELINK, due_rb, 10
        )
    })

    state = sim.step(actions)
    rows = []

    for ids, action in actions.items():
        sinr_db = state["sinrs_db"][ids]
        snr_db = state["snrs_db"][ids]

        if due_rb == 1:
            assert abs(sinr_db - snr_db) < 1e-9
        else:
            assert sinr_db < snr_db

        row = {
            "case": name,
            "link": ":".join(ids),
            "rb": action.rb,
            "bandwidth_hz": action.rx.rb_bandwidth_kHz * 1000,
            "thermal_noise_dbm": action.rx.thermal_noise_dBm,
            "noise_figure_db": action.rx.noise_figure_dB,
            "receiver_noise_dbm": action.rx.rx_noise_floor_dBm,
            "snr_db": snr_db,
            "sinr_db": sinr_db,
            "ideal_rate_mbps": state["capacity_mbps"][ids],
            "sinr_threshold_db": sim.threshold_db,
            "sinr_outage": state["sinr_outage"][ids]
        }

        rows.append(row)

        print(
            f"{name:<10} {row['link']:<16} "
            f"{sinr_db:>12.7f} "
            f"{row['ideal_rate_mbps']:>14.7f} "
            f"{str(row['sinr_outage']):>8}"
        )

    return rows


def main():
    config = {
        "num_rbs": 2,
        "num_cues": 1,
        "num_due_pairs": 1,
        "path_loss_model": FixedPathLoss
    }

    sim = EvaluationSimulator(config, threshold_db=0.0)
    set_noise(sim)

    print("Case       Link                 SINR(dB)   Rate(Mbit/s)   Outage")
    print("----------------------------------------------------------------")

    rows = run_case(sim, "Separate", 1)
    rows.extend(run_case(sim, "Shared", 0))

    root = Path(__file__).resolve().parent.parent
    path = root / "Results" / "radio_metrics_bandwidth_noise.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Noise integration checks passed.")
    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
