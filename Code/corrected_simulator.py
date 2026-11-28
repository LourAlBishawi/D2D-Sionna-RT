from math import log10

from gym_d2d.envs import D2DEnv
from gym_d2d.simulator import Simulator


class CorrectedSimulator(Simulator):
    def received_power(self, tx, rx, power_dbm):
        eirp_dbm = tx.eirp_dBm(power_dbm)
        loss_db = self.path_loss(tx, rx)

        return rx.rx_signal_level_dBm(eirp_dbm, loss_db)

    def _calculate_sinrs(self, actions):
        sinrs = {}

        for ids, action in actions.items():
            rx = action.rx

            signal_dbm = self.received_power(
                action.tx, rx, action.tx_pwr_dBm
            )

            noise_mw = 10 ** (rx.rx_noise_floor_dBm / 10)
            ix_mw = 0.0

            for other_ids, other in actions.items():
                if other_ids == ids:
                    continue

                if other.rb != action.rb:
                    continue

                ix_dbm = self.received_power(
                    other.tx, rx, other.tx_pwr_dBm
                )

                ix_mw += 10 ** (ix_dbm / 10)

            sinrs[ids] = signal_dbm - 10 * log10(noise_mw + ix_mw)

        return sinrs

    def _calculate_snrs(self, actions):
        snrs = {}

        for ids, action in actions.items():
            signal_dbm = self.received_power(
                action.tx, action.rx, action.tx_pwr_dBm
            )

            snrs[ids] = signal_dbm - action.rx.rx_noise_floor_dBm

        return snrs
