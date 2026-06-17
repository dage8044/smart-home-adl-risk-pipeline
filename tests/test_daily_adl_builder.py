import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.daily_adl_builder import build_daily_adl_table


class DailyADLBuilderTest(unittest.TestCase):
    def test_midnight_split_and_percentage(self):
        segments = pd.DataFrame(
            {
                "user_id": ["u1"],
                "activity": ["Sleep"],
                "start_time": ["2026-01-01 23:00:00"],
                "end_time": ["2026-01-02 01:00:00"],
            }
        )

        daily = build_daily_adl_table(segments)

        self.assertEqual(len(daily), 2)
        self.assertAlmostEqual(daily.loc[0, "Sleep"], 3600 / 86400 * 100)
        self.assertAlmostEqual(daily.loc[1, "Sleep"], 3600 / 86400 * 100)

    def test_exclude_other_activity(self):
        segments = pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "activity": ["Cook", "Other_Activity"],
                "start_time": ["2026-01-01 10:00:00", "2026-01-01 11:00:00"],
                "end_time": ["2026-01-01 10:10:00", "2026-01-01 11:10:00"],
            }
        )

        daily = build_daily_adl_table(segments, exclude_activities=["Other_Activity"])

        self.assertIn("Cook", daily.columns)
        self.assertNotIn("Other_Activity", daily.columns)


if __name__ == "__main__":
    unittest.main()

