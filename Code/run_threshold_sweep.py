import json
from pathlib import Path

from evaluation_simulator import EvaluationSimulator
from gym_d2d.actions import Action
from gym_d2d.link_type import LinkType
from gym_d2d.path_loss import LogDistancePathLoss
from noise_model import set_noise
from run_greedy_allocation import allocate, save_csv
from run_initial_baseline import collect_rows
from gym_d2d.actions import Actions


def summarize(rows, decisions, threshold):
    cues = []
    dues = []

    for row in rows:
        if row["link_type"] == "Cellular":
            cues.append(row)
        else:
            dues.append(row)

    cue_rate = sum(row["ideal_rate_mbps"] for row in cues)
    due_rate = sum(row["ideal_rate_mbps"] for row in dues)
    admitted = sum(row["admitted"] for row in decisions)

    return {
        "cue_threshold_db": threshold,
        "due_threshold_db": rows[0]["due_threshold_db"],
        "admitted_d2d_pairs": admitted,
        "unscheduled_d2d_pairs": len(decisions) - admitted,
        "cue_outage_links": sum(row["sinr_outage"] for row in cues),
        "due_outage_links": sum(row["sinr_outage"] for row in dues),
        "minimum_cue_sinr_db": min(row["sinr_db"] for row in cues),
        "cue_sum_ideal_rate_mbps": cue_rate,
        "due_sum_ideal_rate_mbps": due_rate,
        "network_sum_ideal_rate_mbps": cue_rate + due_rate
    }


def main():
    root = Path(__file__).resolve().parent.parent

    with (root / "Configs" / "scenario_initial.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    thresholds = [0.0, 3.0, 6.0, 10.0]
    summaries = []
    all_rows = []
    all_decisions = []

    if settings["experiment"]["initial_path_loss_model"] != "LogDistancePathLoss":
        raise ValueError("This experiment requires LogDistancePathLoss.")

    if settings["experiment"]["reference_temperature_k"] != 290.0:
        raise ValueError("The current noise model requires 290 K.")

    for threshold in thresholds:
        config = settings["simulator"].copy()
        exp = settings["experiment"].copy()
        exp["cue_sinr_threshold_db"] = threshold

        if config["num_cues"] > config["num_rbs"]:
            raise ValueError("Each cellular user requires a separate RB.")

        config["device_config_file"] = (
            root / "Configs" / "topology_seed_42.json"
        )

        sim = EvaluationSimulator(config, threshold_db=threshold)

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

        print()
        print(f"Cellular SINR threshold: {threshold:.1f} dB")
        print("Case           Link           RB    SINR(dB)   Rate(Mbit/s) Outage")
        print("-----------------------------------------------------------------")

        rows = collect_rows(
            sim, Actions(selected), f"Greedy{threshold:g}dB", exp
        )

        for row in rows:
            row["cue_threshold_db"] = threshold
            row["due_threshold_db"] = exp["due_sinr_threshold_db"]

        for decision in decisions:
            decision["cue_threshold_db"] = threshold

        summaries.append(summarize(rows, decisions, threshold))
        all_rows.extend(rows)
        all_decisions.extend(decisions)

    save_csv(root / "Results" / "threshold_sweep_summary.csv", summaries)
    save_csv(root / "Results" / "threshold_sweep_links.csv", all_rows)
    save_csv(root / "Results" / "threshold_sweep_decisions.csv", all_decisions)

    print()
    print("Threshold Sweep Summary")
    print("CUE threshold   Admitted D2D   CUE rate   D2D rate   Network rate")
    print("----------------------------------------------------------------")

    for row in summaries:
        print(
            f"{row['cue_threshold_db']:>10.1f} dB "
            f"{row['admitted_d2d_pairs']:>12} "
            f"{row['cue_sum_ideal_rate_mbps']:>10.6f} "
            f"{row['due_sum_ideal_rate_mbps']:>10.6f} "
            f"{row['network_sum_ideal_rate_mbps']:>13.6f}"
        )

    print()
    print("All rates are ideal Shannon rates in Mbit/s.")
    print("Threshold sweep completed. Three CSV files were saved.")


if __name__ == "__main__":
    main()
