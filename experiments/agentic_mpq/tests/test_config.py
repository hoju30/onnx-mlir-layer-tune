import tempfile
from pathlib import Path
import unittest

from agentic_mpq.config import shared_model, validate_experiment
from agentic_mpq.contracts import ContractError
from agentic_mpq.demo import demo_config


class ConfigTests(unittest.TestCase):
    def test_user_model_and_explicit_environment_precedence_are_recorded(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "config.json"
            path.write_text('{"model_id": "claude-sonnet-5-5"}')
            model = shared_model(path, {})
            self.assertEqual(model["model_id"], "claude-sonnet-5-5")
            override = shared_model(path, {"OPENROUTER_MODEL": "explicit-override"})
            self.assertEqual(override["source"], "environment.OPENROUTER_MODEL")
            self.assertEqual(override["configured_model_id"], "claude-sonnet-5-5")

    def test_selection_and_heldout_samples_cannot_overlap(self):
        config = demo_config()
        config["datasets"]["test"]["sample_ids"] = config["datasets"]["validation"]["sample_ids"]
        with self.assertRaises(ContractError) as raised:
            validate_experiment(config)
        self.assertEqual(raised.exception.code, "DATASET_OVERLAP")

    def test_required_limits_must_be_explicit_and_finite(self):
        for value in (None, float("inf"), False):
            config = demo_config()
            config["budgets"]["max_agent_steps"] = value
            with self.assertRaises(ContractError):
                validate_experiment(config)


if __name__ == "__main__":
    unittest.main()
