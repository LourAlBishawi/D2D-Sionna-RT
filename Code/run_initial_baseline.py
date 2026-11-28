import csv
import json
import random
from pathlib import Path

from evaluation_simulator import EvaluationSimulator
from gym_d2d.actions import Action, Actions
from gym_d2d.link_type import LinkType
from gym_d2d.path_loss import LogDistancePathLoss
from noise_model import set_noise
from radio_metrics import calc_metrics


def collect_rows(sim, actions, name, exp):
    state = sim.step(actions)
    rows = []

    for ids, action in actions.items():
        is_due = action.link_type == LinkType.SIDELINK

        if is_due:
            threshold = exp["due_sinr_threshold_db"]
            link_type = "D2D"
        else:
            threshold = exp["cue_sinr_threshold_db"]
            link_type = "Cellular"

        bandwidth_hz = action.tx.rb_bandwidth_kHz * 1000
        sinr_db = state["sinrs_db"][ids]
        metrics = calc_metrics(sinr_db, bandwidth_hz, threshold)

        row = {
            "case": name,
            "link": ":".join(ids),
            "link_type": link_type,
            "rb": action.rb,
            "tx_power_dbm": action.tx_pwr_dBm,
            "bandwidth_hz": bandwidth_hz,
            "sinr_db": sinr_db,
            "ideal_rate_mbps": metrics["ideal_rate_mbps"],
            "sinr_threshold_db": threshold,
            "sinr_outage": metrics["sinr_outage"]
        }

        rows.append(row)

        print(
            f"{name:<14} {row['link']:<14} "
            f"{action.rb:>2} {sinr_db:>11.4f} "
            f"{row['ideal_rate_mbps']:>12.6f} "
            f"{str(row['sinr_outage']):>7}"
        )

    return rows


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    config = settings["simulator"].copy()
    exp = settings["experiment"]

    if exp["initial_path_loss_model"] != "LogDistancePathLoss":
        raise ValueError("This experiment requires LogDistancePathLoss.")

    if exp["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    if config["num_cues"] > config["num_rbs"]:
        raise ValueError("Each cellular user requires a separate RB.")

    config["device_config_file"] = (
        root / "Configs" / "topology_seed_42.json"
    )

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

    bs = sim.devices["mbs"]
    cue_actions = {}

    for rb, cue_id in enumerate(sorted(sim.devices.cues)):
        cue = sim.devices.cues[cue_id]
        cue_actions[(cue.id, bs.id)] = Action(
            cue, bs, LinkType.UPLINK,
            rb, exp["cue_tx_power_dbm"]
        )

    rng = random.Random(exp["initial_seed"])
    reuse_actions = dict(cue_actions)
    due_power_dbm = 10.0

    if due_power_dbm not in exp["due_power_levels_dbm"]:
        raise ValueError("Baseline D2D power is not an allowed level.")

    for ids in sorted(sim.devices.dues):
        tx, rx = sim.devices.dues[ids]
        rb = rng.randrange(config["num_rbs"])

        reuse_actions[ids] = Action(
            tx, rx, LinkType.SIDELINK, rb, due_power_dbm
        )

    print("Case           Link           RB    SINR(dB)   Rate(Mbit/s) Outage")
    print("-----------------------------------------------------------------")

    base_rows = collect_rows(
        sim, Actions(cue_actions), "CellularOnly", exp
    )

    reuse_rows = collect_rows(
        sim, Actions(reuse_actions), "RandomReuse", exp
    )

    base_sinr = {
        row["link"]: row["sinr_db"] for row in base_rows
    }

    for row in reuse_rows:
        if row["link_type"] == "Cellular":
            if row["sinr_db"] > base_sinr[row["link"]] + 1e-9:
                raise ValueError("Unexpected cellular SINR increase.")

    rows = base_rows + reuse_rows
    path = root / "Results" / "initial_baseline.csv"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Baseline consistency check passed.")
    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
