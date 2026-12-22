import io
import time
import unittest
from unittest.mock import patch

from utils.logger import ProgressMonitor, format_elapsed, log_event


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

    def test_monitor_reports_progress_heartbeat_and_stall(self):
        stream = FlushAwareStream()

        with patch("utils.logger.sys.stdout", stream):
            with ProgressMonitor(
                "EVAL",
                "Scenario 1",
                heartbeat_interval=0.01,
                stall_after=0.05,
                log_interval_seconds=1,
                log_interval_steps=100,
            ) as monitor:
                monitor.report("Requests: 1/3", current=1, total=3, unit="requests")
                time.sleep(0.04)
                monitor.report("Still on request 1", current=1, total=3, unit="requests")
                time.sleep(0.025)

        output = stream.getvalue()
        self.assertIn("[EVAL] START", output)
        self.assertIn("Requests: 1/3", output)
        self.assertIn("[HEARTBEAT]", output)
        self.assertRegex(output, r"\[HEARTBEAT\].*Requests: 1/3")
        self.assertIn("[WARNING] No progress detected", output)
        self.assertIn("[EVAL] COMPLETE", output)
        self.assertGreater(stream.flush_count, 0)

    def test_elapsed_time_uses_hour_minute_second_format(self):
        self.assertEqual(format_elapsed(4515), "01:15:15")


if __name__ == "__main__":
    unittest.main()
