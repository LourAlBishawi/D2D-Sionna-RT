from corrected_simulator import CorrectedSimulator
from radio_metrics import calc_metrics


class EvaluationSimulator(CorrectedSimulator):
    def __init__(self, env_config, threshold_db=0.0):
        super().__init__(env_config)
        self.threshold_db = threshold_db

    def step(self, actions):
        sinrs = self._calculate_sinrs(actions)
        snrs = self._calculate_snrs(actions)

        se = {}
        rates = {}
        capacities = {}
        outages = {}

        for ids, action in actions.items():
            bandwidth_hz = action.tx.rb_bandwidth_kHz * 1000

            result = calc_metrics(
                sinrs[ids],
                bandwidth_hz,
                self.threshold_db
            )

            se[ids] = result["spectral_efficiency_bps_hz"]
            rates[ids] = result["ideal_rate_bps"]
            capacities[ids] = result["ideal_rate_mbps"]
            outages[ids] = result["sinr_outage"]

        return {
            "sinrs_db": sinrs,
            "snrs_db": snrs,
            "spectral_efficiency_bps_hz": se,
            "rate_bps": rates,
            "capacity_mbps": capacities,
            "sinr_outage": outages
        }
