from pathlib import Path
import importlib.util
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.level_builder import build_standard_level


def load_practice_script():
    path = ROOT / "scripts" / "render_untrained_practice_video.py"
    spec = importlib.util.spec_from_file_location("render_untrained_practice_video", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class UntrainedPracticeTests(unittest.TestCase):
    def test_untrained_attempt_collects_transitions_without_policy_update(self):
        script = load_practice_script()
        level = build_standard_level(width=128, seed=12)
        buffer = []
        attempt = script.run_untrained_attempt(level.rows, level.start_x, number=1, seed=99, max_steps=30, buffer=buffer)
        self.assertGreater(len(attempt.actions), 0)
        self.assertEqual(len(buffer), len(attempt.actions))
        self.assertEqual(attempt.buffer_start, 0)
        self.assertEqual(attempt.buffer_end, len(buffer))
        self.assertTrue(all("state" in transition and "action" in transition for transition in buffer))

    def test_policy_training_updates_q_values_from_attempt_transitions(self):
        script = load_practice_script()
        level = build_standard_level(width=128, seed=12)
        buffer = []
        attempt = script.run_untrained_attempt(level.rows, level.start_x, number=1, seed=99, max_steps=30, buffer=buffer)
        table = {}
        update = script.train_policy(table, buffer[attempt.buffer_start : attempt.buffer_end], attempt.number)
        self.assertEqual(update.transitions, len(buffer))
        self.assertGreater(update.policy_states, 0)
        self.assertTrue(any(any(value != 0 for value in values) for values in table.values()))


if __name__ == "__main__":
    unittest.main()
