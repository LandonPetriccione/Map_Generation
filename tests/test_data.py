from pathlib import Path
import unittest

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.data import GridValidationError, Level, chunk_level, read_level, split_level_names, vocabulary
from plg.sample_levels import GRID_HEIGHT, KNOWN_TILES, create_sample_level


class DataPipelineTests(unittest.TestCase):
    def test_chunking_keeps_fixed_width(self):
        level = Level("demo", tuple("abcdef" for _ in range(16)))
        chunks = chunk_level(level, width=3, stride=2)
        self.assertEqual([chunk.name for chunk in chunks], ["demo@0000", "demo@0002"])
        self.assertEqual(chunks[1].rows[0], "cde")

    def test_rejects_non_rectangular_grid(self):
        path = ROOT / "tests" / "fixtures" / "non_rectangular.txt"
        with self.assertRaises(GridValidationError):
            read_level(path, expected_height=0)

    def test_whole_level_split_is_disjoint_and_deterministic(self):
        names = [f"level_{number}" for number in range(10)]
        first = split_level_names(names, seed=7)
        self.assertEqual(first, split_level_names(names, seed=7))
        self.assertEqual(len(set().union(*map(set, first.values()))), len(names))

    def test_split_ratios_control_held_out_level_counts(self):
        splits = split_level_names([f"level_{number}" for number in range(10)], seed=7, validation_fraction=0.2, test_fraction=0.3)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 3)
        self.assertEqual(len(splits["train"]), 5)

    def test_vocabulary_is_stable(self):
        levels = [Level("a", ("X-",) * 16), Level("b", ("oX",) * 16)]
        self.assertEqual(vocabulary(levels), ["-", "X", "o"])

    def test_original_sample_levels_are_rectangular_and_use_known_tiles(self):
        rows = create_sample_level(24, width=96)
        self.assertEqual(len(rows), GRID_HEIGHT)
        self.assertTrue(all(len(row) == 96 for row in rows))
        self.assertTrue(set("".join(rows)).issubset(KNOWN_TILES))
        self.assertIn("X", "".join(rows))


if __name__ == "__main__":
    unittest.main()
