import csv
import json
from pathlib import Path

from evaluation_simulator import EvaluationSimulator
from gym_d2d.actions import Action, Actions
from gym_d2d.link_type import LinkType
from gym_d2d.path_loss import LogDistancePathLoss
from noise_model import set_noise
from radio_metrics import calc_metrics
from run_initial_baseline import collect_rows


def evaluate(sim, actions, exp):
    state = sim.step(Actions(actions))
    score = 0.0

    for ids, action in actions.items():
        is_due = action.link_type == LinkType.SIDELINK

        if is_due:
            threshold = exp["due_sinr_threshold_db"]
        else:
            threshold = exp["cue_sinr_threshold_db"]

        sinr_db = state["sinrs_db"][ids]

        if sinr_db < threshold:
            return False, 0.0

        if is_due:
            bandwidth_hz = action.tx.rb_bandwidth_kHz * 1000
            metrics = calc_metrics(sinr_db, bandwidth_hz, threshold)
            score += metrics["ideal_rate_mbps"]

    return True, score


def allocate(sim, cue_actions, exp):
    selected = dict(cue_actions)
    decisions = []

    feasible, _ = evaluate(sim, selected, exp)

    if not feasible:
        raise ValueError("Cellular-only links do not meet the threshold.")

    powers = sorted(exp["due_power_levels_dbm"])

    for ids in sorted(sim.devices.dues):
        tx, rx = sim.devices.dues[ids]
        best_action = None
        best_score = -1.0

        for power in powers:
            if power < sim.config.due_min_tx_power_dBm:
                raise ValueError("D2D power is below the configured minimum.")

            if power > sim.config.due_max_tx_power_dBm:
                raise ValueError("D2D power exceeds the configured maximum.")

            for rb in range(sim.config.num_rbs):
                action = Action(
                    tx, rx, LinkType.SIDELINK, rb, power
                )

                trial = dict(selected)
                trial[ids] = action

                feasible, score = evaluate(sim, trial, exp)

                if feasible and score > best_score + 1e-12:
                    best_action = action
                    best_score = score

        decision = {
            "link": ":".join(ids),
            "admitted": best_action is not None,
            "rb": "",
            "tx_power_dbm": "",
            "reason": "No feasible candidate"
        }

        if best_action is not None:
            selected[ids] = best_action
            decision["rb"] = best_action.rb
            decision["tx_power_dbm"] = best_action.tx_pwr_dBm
            decision["reason"] = "All active links meet their thresholds"

        decisions.append(decision)

    feasible, _ = evaluate(sim, selected, exp)

    if not feasible:
        raise ValueError("Final allocation violates an SINR threshold.")

    return selected, decisions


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

    cue_actions = {}
    bs = sim.devices["mbs"]

    for rb, cue_id in enumerate(sorted(sim.devices.cues)):
        cue = sim.devices.cues[cue_id]

        cue_actions[(cue.id, bs.id)] = Action(
            cue, bs, LinkType.UPLINK,
            rb, exp["cue_tx_power_dbm"]
        )

    selected, decisions = allocate(sim, cue_actions, exp)

    print("Case           Link           RB    SINR(dB)   Rate(Mbit/s) Outage")
    print("-----------------------------------------------------------------")

    rows = collect_rows(
        sim, Actions(selected), "GreedyReuse", exp
    )

    admitted = sum(row["admitted"] for row in decisions)

    print()
    print(f"Admitted D2D pairs: {admitted} / {len(decisions)}")
    print(f"Unscheduled D2D pairs: {len(decisions) - admitted}")
    print("Final active-link SINR constraints passed.")

    result_path = root / "Results" / "initial_greedy.csv"
    decision_path = root / "Results" / "initial_greedy_decisions.csv"

    save_csv(result_path, rows)
    save_csv(decision_path, decisions)

    print(f"Link results saved to: {result_path}")
    print(f"Admission decisions saved to: {decision_path}")


if __name__ == "__main__":
    main()
