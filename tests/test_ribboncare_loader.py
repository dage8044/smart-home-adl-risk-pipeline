import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ribboncare_loader import standardize_ribboncare_columns


class RibboncareLoaderTest(unittest.TestCase):
    def test_standardize_with_activity_mapping(self):
        raw = pd.DataFrame(
            {
                "subject_id": ["R001"],
                "event_time": ["2026-03-01 08:00:00"],
                "device_id": ["M03"],
                "room": ["kitchen"],
                "state": ["ON"],
                "adl_label": ["Cooking"],
            }
        )

        events = standardize_ribboncare_columns(raw, activity_mapping={"Cooking": "Cook"})

        self.assertEqual(list(events.columns), [
            "user_id",
            "timestamp",
            "sensor_id",
            "sensor_type",
            "location",
            "value",
            "activity",
        ])
        self.assertEqual(events.loc[0, "activity"], "Cook")

    def test_activity_label_required(self):
        raw = pd.DataFrame(
            {
                "user_id": ["R001"],
                "timestamp": ["2026-03-01 08:00:00"],
                "sensor_id": ["M03"],
                "location": ["kitchen"],
                "value": ["ON"],
            }
        )

        with self.assertRaises(ValueError):
            standardize_ribboncare_columns(raw, require_activity_label=True)


if __name__ == "__main__":
    unittest.main()

