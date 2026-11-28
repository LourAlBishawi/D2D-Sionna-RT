from math import log10

from gym_d2d.actions import Action, Actions
from gym_d2d.link_type import LinkType
from gym_d2d.path_loss import PathLoss
from gym_d2d.envs import D2DEnv
from corrected_simulator import CorrectedSimulator as Simulator


class FixedPathLoss(PathLoss):
    def __call__(self, tx, rx):
        return 80.0


def to_mw(power_dbm):
    return 10 ** (power_dbm / 10)


def calc_ref(sim, actions, target):
    rx = target.rx

    signal_dbm = rx.rx_signal_level_dBm(
        target.tx.eirp_dBm(target.tx_pwr_dBm),
        sim.path_loss(target.tx, rx)
    )

    noise_mw = to_mw(rx.rx_noise_floor_dBm)
    ix_mw = 0.0

    for action in actions.values():
        if action == target:
            continue

        if action.rb != target.rb:
            continue

        ix_dbm = rx.rx_signal_level_dBm(
            action.tx.eirp_dBm(action.tx_pwr_dBm),
            sim.path_loss(action.tx, rx)
        )

        ix_mw += to_mw(ix_dbm)

    sinr_db = signal_dbm - 10 * log10(noise_mw + ix_mw)

    return signal_dbm, rx.rx_noise_floor_dBm, sinr_db


def run_case(sim, due_rb, title):
    bs = sim.devices["mbs"]

    cue = next(iter(sim.devices.cues.values()))
    due_tx, due_rx = next(iter(sim.devices.dues.values()))

    cue_action = Action(cue, bs, LinkType.UPLINK, 0, 10.0)
    due_action = Action(due_tx, due_rx, LinkType.SIDELINK, due_rb, 10.0)

    actions = Actions({
        (cue.id, bs.id): cue_action,
        (due_tx.id, due_rx.id): due_action
    })

    state = sim.step(actions)

    print()
    print("------------------------------------------------------------")
    print(title)
    print("------------------------------------------------------------")

    for ids, action in actions.items():
        signal_dbm, noise_dbm, ref_db = calc_ref(sim, actions, action)
        original_db = state["sinrs_db"][ids]
        assert abs(original_db - ref_db) < 1e-6, "SINR mismatch"

        print(f"Link: {ids[0]} -> {ids[1]}")
        print(f"Resource block: {action.rb}")
        print(f"Received signal: {signal_dbm:.4f} dBm")
        print(f"Noise including noise figure: {noise_dbm:.4f} dBm")
        print(f"Corrected SINR: {original_db:.4f} dB")
        print(f"Reference SINR: {ref_db:.4f} dB")
        print(f"Difference: {original_db - ref_db:.4f} dB")
        print()


def main():
    config = {
        "num_rbs": 2,
        "num_cues": 1,
        "num_due_pairs": 1,
        "path_loss_model": FixedPathLoss
    }

    sim = Simulator(config)

    run_case(sim, 1, "Case 1: Separate resource blocks")
    run_case(sim, 0, "Case 2: Shared resource block")

    print("Radio model diagnostic completed.")


if __name__ == "__main__":
    main()
