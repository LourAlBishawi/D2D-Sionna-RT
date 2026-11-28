import csv
from math import isclose, isfinite

from gym_d2d.path_loss import PathLoss


class TablePathLoss(PathLoss):
    def __init__(self, carrier_freq_GHz, file_path):
        super().__init__(carrier_freq_GHz)
        self.links = {}

        with file_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                ids = (row["tx_id"], row["rx_id"])
                frequency_hz = float(row["frequency_hz"])
                loss_db = float(row["path_loss_db"])
                distance_m = float(row["distance_m"])

                if ids in self.links:
                    raise ValueError(f"Duplicate channel: {ids}")

                if not isclose(
                    frequency_hz,
                    carrier_freq_GHz * 1e9,
                    rel_tol=1e-9
                ):
                    raise ValueError("Channel frequency does not match.")

                if not isfinite(loss_db):
                    raise ValueError(f"Invalid path loss: {ids}")

                if not isfinite(distance_m) or distance_m <= 0:
                    raise ValueError(f"Invalid distance: {ids}")

                self.links[ids] = (loss_db, distance_m)

    def __call__(self, tx, rx):
        ids = (str(tx.id), str(rx.id))

        if ids not in self.links:
            raise KeyError(f"Missing channel: {ids}")

        loss_db, saved_distance = self.links[ids]
        current_distance = tx.position.distance(rx.position)

        if not isclose(
            current_distance,
            saved_distance,
            rel_tol=1e-9,
            abs_tol=1e-6
        ):
            raise ValueError(f"Topology does not match channel table: {ids}")

        return loss_db
