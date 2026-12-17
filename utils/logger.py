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
        self._csv_writer.writerow(["episode", "acceptance_ratio", "total_deploy_cost"])

    def log(self, m: EpisodeMetrics):
        self._csv_writer.writerow(
            [
                m.episode,
                round(m.acceptance_ratio, 4),
                round(m.total_deploy_cost, 4),
            ]
        )
        self._csv_file.flush()

    def close(self):
        self._csv_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()