import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.emergency_dataset import EmergencyWindowDataset


class EmergencyDatasetTest(unittest.TestCase):
    def test_pre_event_labels_and_post_event_exclusion(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"] * 12,
                "date": pd.date_range("2026-03-01", periods=12).astype(str),
                "Cook": [1.0] * 12,
                "Sleep": [30.0] * 12,
            }
        )
        events = pd.DataFrame(
            {
                "user_id": ["R001"],
                "event_date": ["2026-03-10"],
                "event_type": ["unknown"],
                "data_start_date": ["2026-03-05"],
                "data_end_date": ["2026-03-09"],
            }
        )

        dataset = EmergencyWindowDataset(
            daily,
            events,
            window_size=5,
            pre_event_days=30,
            exclude_post_event=True,
        )
        metadata = dataset.metadata_frame()

        self.assertIn(1, metadata["label"].tolist())
        self.assertNotIn("2026-03-10", metadata["target_date"].tolist())
        positive = metadata[metadata["label"] == 1].iloc[0]
        self.assertEqual(positive["sampling_source"], "emergency_pre_event")
        self.assertGreaterEqual(positive["days_before_event"], 1)


if __name__ == "__main__":
    unittest.main()

