import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.window_dataset import DailyADLWindowDataset


class WindowDatasetTest(unittest.TestCase):
    def test_window_shape_and_target_date(self):
        daily = pd.DataFrame(
            {
                "user_id": ["u1"] * 15,
                "date": pd.date_range("2026-01-01", periods=15).astype(str),
                "Cook": list(range(15)),
                "Sleep": list(range(15, 30)),
            }
        )

        dataset = DailyADLWindowDataset(daily, window_size=15)

        self.assertEqual(dataset.X.shape, (1, 14, 2))
        self.assertEqual(dataset.y.shape, (1, 2))
        self.assertEqual(dataset.metadata[0].target_date, "2026-01-15")

    def test_windows_do_not_cross_user_boundary(self):
        daily = pd.DataFrame(
            {
                "user_id": ["u1"] * 14 + ["u2"] * 14,
                "date": list(pd.date_range("2026-01-01", periods=14).astype(str)) * 2,
                "Cook": list(range(28)),
            }
        )

        dataset = DailyADLWindowDataset(daily, window_size=15)

        self.assertEqual(len(dataset), 0)


if __name__ == "__main__":
    unittest.main()

