import json
import tempfile
import unittest
from pathlib import Path

from data.generate_episodes import (
    _require_reusable_episode,
    normalize_dataset_version,
    validate_generated_episode,
)
from data.loader import _node_id
from experiment_config import load_experiment_config, resolve_scenario


class ConfigAndGenerationTests(unittest.TestCase):
    def test_dataset_version_normalization(self):
        self.assertEqual(normalize_dataset_version("67"), "67")
        self.assertEqual(normalize_dataset_version("v67"), "67")
        self.assertEqual(normalize_dataset_version("V67"), "67")

    def test_node_ids_accept_numeric_and_prefixed_names(self):
        self.assertEqual(_node_id(67), 67)
        self.assertEqual(_node_id("67"), 67)
        self.assertEqual(_node_id("v67"), 67)

    def test_scenario_resolution_is_case_insensitive(self):
        config = load_experiment_config()
        scenario = resolve_scenario(config, "cogent", "uniform", "normal")
        self.assertEqual(scenario, ("COGENT", "Uniform", "Normal"))

    def test_generated_episode_validation_detects_wrong_time_span(self):
        source = [{"T": 0, "F_r": [0, 1], "b_r": 5.0}] * 100
        wrong = {
            "R": [
                {"T": float(i), "F_r": [0, 1], "b_r": 5.0}
                for i in range(500)
            ]
        }
        valid, reason = validate_generated_episode(wrong, source, 50)
        self.assertFalse(valid)
        self.assertIn("time span", reason)

    def test_validation_accepts_matching_episode(self):
        source = [{"T": float(i), "F_r": [0, 1], "b_r": 5.0} for i in range(50)]
        episode = {"R": [dict(r) for r in source]}
        valid, reason = validate_generated_episode(episode, source, 50)
        self.assertTrue(valid)
        self.assertEqual(reason, "ok")

    def test_invalid_existing_episode_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "episode_0000.json"
            original = '{"keep": "existing contents"}'
            path.write_text(original, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "invalid episode structure"):
                _require_reusable_episode(str(path), [], 50)

            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_corrected_cogent_episode_matches_source_horizon(self):
        with open("data/testcase/cogent_uniform_normal.json", "r", encoding="utf-8") as f:
            source = json.load(f)
        with open("data/test/cogent/uniform/normal/episode_0000.json", "r", encoding="utf-8") as f:
            episode = json.load(f)
        valid, reason = validate_generated_episode(episode, source["R"], 50)
        self.assertTrue(valid, reason)


if __name__ == "__main__":
    unittest.main()
