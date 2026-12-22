import io
import time
import unittest
from unittest.mock import patch

from utils.logger import (
    ProgressMonitor,
    format_elapsed,
    log_event,
    log_evaluation_file,
    log_training_episode,
)


class FlushAwareStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flush_count = 0

    def flush(self):
        self.flush_count += 1
        super().flush()


class ProgressLoggingTests(unittest.TestCase):
    def test_log_event_is_timestamped_and_flushed(self):
        stream = FlushAwareStream()

        log_event("TRAIN", "Episode 1/2", stream=stream)

        self.assertRegex(stream.getvalue(), r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[+-]\d{4} \[TRAIN\]")
        self.assertIn("Episode 1/2", stream.getvalue())
        self.assertGreater(stream.flush_count, 0)

    def test_monitor_emits_only_stage_boundaries_after_time_passes(self):
        stream = FlushAwareStream()

        with patch("utils.logger.sys.stdout", stream):
            with ProgressMonitor("EVAL", "Scenario 1"):
                time.sleep(0.06)

        output = stream.getvalue()
        self.assertIn("[EVAL] START", output)
        self.assertIn("[EVAL] COMPLETE", output)
        self.assertNotIn("[HEARTBEAT]", output)
        self.assertNotIn("[WARNING]", output)
        self.assertNotIn("Progress:", output)
        self.assertGreater(stream.flush_count, 0)

    def test_monitor_preserves_failure_logging(self):
        stream = FlushAwareStream()

        with patch("utils.logger.sys.stdout", stream):
            with self.assertRaisesRegex(ValueError, "invalid scenario"):
                with ProgressMonitor("TRAIN", "Running episode"):
                    raise ValueError("invalid scenario")

        self.assertIn("[TRAIN] FAILED", stream.getvalue())
        self.assertIn("ValueError: invalid scenario", stream.getvalue())

    def test_training_progress_is_logged_once_per_completed_episode(self):
        stream = FlushAwareStream()

        with patch("utils.logger.sys.stdout", stream):
            for episode in range(1, 3):
                log_training_episode(
                    episode,
                    2,
                    "NSF-Centers-Easy",
                    15,
                    5,
                    0.75,
                    1234.5,
                    135,
                    episode * 135,
                    metrics="VGAE loss: 0.1250",
                )

        lines = [line for line in stream.getvalue().splitlines() if "[TRAIN]" in line]
        self.assertEqual(len(lines), 2)
        self.assertIn("Episode 1/2 | Scenario: NSF-Centers-Easy", lines[0])
        self.assertIn("Duration: 00:02:15 | Elapsed: 00:02:15", lines[0])
        self.assertIn("VGAE loss: 0.1250", lines[0])

    def test_evaluation_progress_is_logged_once_per_completed_file(self):
        stream = FlushAwareStream()

        with patch("utils.logger.sys.stdout", stream):
            for file_index in range(1, 3):
                log_evaluation_file(
                    file_index,
                    2,
                    f"episode_{file_index:04d}.json",
                    "NSF-Centers-Easy",
                    100,
                    82,
                    18,
                    0.82,
                    1420.5,
                    90,
                )

        lines = [line for line in stream.getvalue().splitlines() if "[EVAL]" in line]
        self.assertEqual(len(lines), 2)
        self.assertIn("File 1/2 | episode_0001.json | NSF-Centers-Easy", lines[0])
        self.assertIn("Requests: 100 | Accepted: 82 | Rejected: 18", lines[0])
        self.assertIn("AR: 0.820 | Cost: 1420.50 | Duration: 00:01:30", lines[0])

    def test_elapsed_time_uses_hour_minute_second_format(self):
        self.assertEqual(format_elapsed(4515), "01:15:15")


if __name__ == "__main__":
    unittest.main()
