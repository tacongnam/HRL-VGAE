import os
import csv
from utils.metrics import EpisodeMetrics

class TrainingLogger:
    def __init__(
        self,
        log_dir: str = "runs",
        csv_path: str = "training_log.csv",
        use_tb: bool = False,
    ):
        csv_dir = os.path.dirname(os.path.abspath(csv_path))
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        self.csv_path = csv_path
        self._csv_file = open(csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "episode",
            "hl_reward",
            "ll_reward",
            "vgae_loss",
            "hl_loss",
            "ll_loss",
            "accepted",
            "rejected",
            "expired",
            "acceptance_ratio",
            "total_deploy_cost",
            "cost_per_accepted",
            "normalized_cost",
            "cost_reference_min",
            "cost_reference_max",
        ])

    def log(self, m: EpisodeMetrics):
        self._csv_writer.writerow(
            [
                m.episode,
                round(m.hl_reward, 6),
                round(m.ll_reward, 6),
                round(m.vgae_loss, 6),
                round(m.hl_loss, 6),
                round(m.ll_loss, 6),
                m.accepted,
                m.rejected,
                m.expired,
                round(m.acceptance_ratio, 4),
                round(m.total_deploy_cost, 4),
                round(m.cost_per_accepted, 4) if m.cost_per_accepted is not None else "",
                round(m.normalized_cost, 6) if m.normalized_cost is not None else "",
                round(m.cost_reference_min, 6),
                round(m.cost_reference_max, 6),
            ]
        )
        self._csv_file.flush()

    def close(self):
        self._csv_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()