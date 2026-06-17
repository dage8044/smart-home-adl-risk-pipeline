import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.event_merger import merge_consecutive_activities


class EventMergerTest(unittest.TestCase):
    def test_merge_consecutive_same_activity(self):
        events = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1"],
                "timestamp": [
                    "2026-01-01 10:00:00",
                    "2026-01-01 10:00:05",
                    "2026-01-01 10:00:10",
                ],
                "activity": ["Cook", "Cook", "Sleep"],
            }
        )

        segments = merge_consecutive_activities(events)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments.loc[0, "activity"], "Cook")
        self.assertEqual(segments.loc[0, "duration_seconds"], 5)


if __name__ == "__main__":
    unittest.main()

