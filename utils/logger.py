import os
import csv
import sys
import time
from datetime import datetime
from utils.metrics import EpisodeMetrics


def log_event(prefix: str, message: str, *, stream=None) -> None:
    """Print a timestamped progress message without buffering it."""
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
    print(f"{timestamp} [{prefix}] {message}", file=stream or sys.stdout, flush=True)


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def log_training_episode(
    episode: int,
    total_episodes: int,
    scenario: str,
    accepted: int,
    rejected: int,
    acceptance_ratio: float,
    cost: float,
    duration: float,
    cumulative_elapsed: float,
    metrics: str = "",
) -> None:
    details = (
        f"Episode {episode}/{total_episodes} | Scenario: {scenario} | "
        f"Accepted: {accepted} | Rejected: {rejected} | "
        f"AR: {acceptance_ratio:.3f} | Cost: {cost:.2f} | "
        f"Duration: {format_elapsed(duration)} | "
        f"Elapsed: {format_elapsed(cumulative_elapsed)}"
    )
    if metrics:
        details = f"{details} | {metrics}"
    log_event("TRAIN", details)


def log_evaluation_file(
    file_index: int,
    total_files: int,
    filename: str,
    scenario: str,
    requests: int,
    accepted: int,
    rejected: int,
    acceptance_ratio: float,
    cost: float,
    duration: float,
    metrics: str = "",
) -> None:
    details = (
        f"File {file_index}/{total_files} | {filename} | {scenario} | "
        f"Requests: {requests} | Accepted: {accepted} | Rejected: {rejected} | "
        f"AR: {acceptance_ratio:.3f} | Cost: {cost:.2f} | "
        f"Duration: {format_elapsed(duration)}"
    )
    if metrics:
        details = f"{details} | {metrics}"
    log_event("EVAL", details)


class ProgressMonitor:
    """Emit operation start and completion messages."""

    def __init__(self, stage: str, detail: str):
        self.stage = stage
        self.detail = detail
        self.started_at = 0.0
        self._active = False

    def start(self):
        if self._active:
            return self
        self.started_at = time.monotonic()
        self._active = True
        log_event(self.stage, f"START | {self.detail}")
        return self

    def finish(self, error: BaseException | None = None) -> None:
        if not self._active:
            return
        elapsed = format_elapsed(time.monotonic() - self.started_at)
        if error is None:
            log_event(self.stage, f"COMPLETE | Duration: {elapsed}")
        else:
            log_event(
                self.stage,
                f"FAILED | Duration: {elapsed} | {type(error).__name__}: {error}",
            )
        self._active = False

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, _traceback):
        self.finish(exc_value)
        return False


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