import os
import csv
import sys
import threading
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


class ProgressMonitor:
    """Emit operation boundaries, throttled counter progress, and timed heartbeats."""

    def __init__(
        self,
        stage: str,
        detail: str,
        *,
        heartbeat_interval: float = 45.0,
        stall_after: float = 120.0,
        log_interval_steps: int = 25,
        log_interval_seconds: float = 30.0,
        warn_on_stall: bool = True,
    ):
        self.stage = stage
        self.detail = detail
        self.heartbeat_interval = max(0.01, heartbeat_interval)
        self.stall_after = max(self.heartbeat_interval, stall_after)
        self.log_interval_steps = max(1, log_interval_steps)
        self.log_interval_seconds = max(0.01, log_interval_seconds)
        self.warn_on_stall = warn_on_stall
        self.started_at = 0.0
        self._last_progress_at = 0.0
        self._last_log_at = 0.0
        self._last_counter = None
        self._last_logged_counter = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._active = False
        self._warned_stall = False

    def start(self):
        if self._active:
            return self
        now = time.monotonic()
        self.started_at = self._last_progress_at = self._last_log_at = now
        self._active = True
        log_event(self.stage, f"START | {self.detail}")
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()
        return self

    def set_stage(self, stage: str, detail: str) -> None:
        with self._lock:
            self.stage = stage
            self.detail = detail
            self._last_progress_at = time.monotonic()
            self._last_counter = None
            self._last_logged_counter = None
            self._warned_stall = False

    def report(
        self,
        detail: str,
        *,
        current: int | None = None,
        total: int | None = None,
        unit: str = "steps",
    ) -> None:
        now = time.monotonic()
        count_text = ""
        if current is not None:
            count_text = str(current) if total is None else f"{current}/{total}"
        with self._lock:
            heartbeat_detail = (
                f"{unit.capitalize()}: {count_text} | {detail}" if count_text else detail
            )
            self.detail = heartbeat_detail
            counter_changed = current is not None and current != self._last_counter
            if counter_changed:
                self._last_counter = current
                self._last_progress_at = now
                self._warned_stall = False
            elif current is None:
                self._last_progress_at = now
            should_log = (
                current is not None
                and (
                    self._last_logged_counter is None
                    or current - self._last_logged_counter >= self.log_interval_steps
                    or (counter_changed and total is not None and current >= total)
                )
            ) or now - self._last_log_at >= self.log_interval_seconds
            stage = self.stage
            elapsed = now - self.started_at
            if should_log:
                if current is not None:
                    self._last_logged_counter = current
                self._last_log_at = now
        if should_log:
            counter = ""
            if current is not None:
                count_text = str(current) if total is None else f"{current}/{total}"
                counter = f"{unit.capitalize()}: {count_text} | "
            log_event(stage, f"Progress: {counter}{detail} | Elapsed: {format_elapsed(elapsed)}")

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_interval):
            now = time.monotonic()
            with self._lock:
                stage = self.stage
                detail = self.detail
                elapsed = now - self.started_at
                stalled_for = now - self._last_progress_at
                warn = (
                    self.warn_on_stall
                    and stalled_for >= self.stall_after
                    and not self._warned_stall
                )
                if warn:
                    self._warned_stall = True
            log_event(
                "HEARTBEAT",
                f"Stage: {stage} | {detail} | Elapsed: {format_elapsed(elapsed)}",
            )
            if warn:
                log_event(
                    "WARNING",
                    f"No progress detected for {format_elapsed(stalled_for)}. "
                    f"Stage: {stage} | {detail}",
                )

    def finish(self, error: BaseException | None = None) -> None:
        if not self._active:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.1, self.heartbeat_interval))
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