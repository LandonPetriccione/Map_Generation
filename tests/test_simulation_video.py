from pathlib import Path
import importlib.util
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.level_builder import build_standard_level
from plg.playability import evaluate_playability


def load_video_script():
    path = ROOT / "scripts" / "render_simulation_video.py"
    spec = importlib.util.spec_from_file_location("render_simulation_video", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class SimulationVideoTests(unittest.TestCase):
    def test_playback_sampling_keeps_endpoints_and_interactions(self):
        script = load_video_script()
        level = build_standard_level(width=128, seed=8)
        result = evaluate_playability(level.rows, level.start_x)
        indices = script._select_playback_indices(result.events, maximum=14)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], len(result.events))
        self.assertLessEqual(len(indices), 14)
        self.assertTrue(any(result.events[index - 1].action.startswith("jump") for index in indices if index))

    def test_metadata_stats_sums_sources_and_windows(self):
        script = load_video_script()
        stats = script._metadata_stats(ROOT / "data" / "processed_w32" / "metadata.json")
        self.assertGreater(stats["source_levels"], 0)
        self.assertEqual(stats["total_windows"], sum(stats["window_counts"].values()))
        self.assertEqual((stats["grid_height"], stats["window_width"]), (14, 32))

    def test_raw_vae_candidates_are_reported_as_rejected(self):
        script = load_video_script()
        candidates = script._load_rejected_candidates(ROOT / "artifacts" / "playability" / "levels")
        self.assertGreaterEqual(len(candidates), 1)
        self.assertEqual(candidates[0].reason, "level does not meet structural standards")
        self.assertTrue(candidates[0].missing_tiles)

    def test_playback_sampling_keeps_the_final_pipe_to_goal_walk(self):
        script = load_video_script()
        level = build_standard_level(width=128, seed=8)
        result = evaluate_playability(level.rows, level.start_x)
        indices = script._select_playback_indices(result.events, maximum=60, path=result.path, rows=level.rows)
        last_pipe = max(x for row in level.rows for x, tile in enumerate(row) if tile == "<")
        tail_start = next(index for index, (x, _) in enumerate(result.path) if x >= last_pipe - 2)
        self.assertTrue(set(range(tail_start, len(result.path))).issubset(indices))

    def test_stress_variants_add_enemies_and_fail_physics(self):
        script = load_video_script()
        level = build_standard_level(width=128, seed=8)
        result = evaluate_playability(level.rows, level.start_x)
        playback = script.Playback("test", level.rows, None, level.start_x, {}, result)
        variants = script._stress_failure_candidates(playback)
        self.assertEqual([variant.name for variant in variants], ["enemy_wall", "wide_void"])
        self.assertTrue(all(not evaluate_playability(variant.rows, level.start_x).playable for variant in variants))
        self.assertGreater(variants[0].rows[12].count("E"), level.rows[12].count("E"))


if __name__ == "__main__":
    unittest.main()
