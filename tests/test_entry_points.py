"""Resolve coordinator entry points without importing simulator-owned runners."""
from pathlib import Path
import unittest

from rgbd_servoing.simulation.benchmark import one_shot_comparison


ROOT = Path(__file__).resolve().parents[1]


class CoordinatorEntryPointTests(unittest.TestCase):
    def test_all_coordinator_entry_points_exist(self):
        self.assertEqual(one_shot_comparison.REPO_ROOT, ROOT)
        for architecture, path in (
            ('A3', one_shot_comparison.GEOMETRY),
            ('A4', one_shot_comparison.CORNER),
            ('A5', one_shot_comparison.A5_ADAPTER),
        ):
            with self.subTest(architecture=architecture):
                self.assertTrue(path.is_relative_to(ROOT), str(path))
                self.assertTrue(path.is_file(), f'{architecture} runner missing: {path}')


if __name__ == '__main__':
    unittest.main()
