import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly.double_step_detector import run_double_step_detection


class DoubleStepDetectorTest(unittest.TestCase):
    def test_final_anomaly_requires_zscore_and_activity_deviation(self):
        train_predictions = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1"],
                "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                "true_Cook": [10.0, 10.0, 10.0],
                "pred_Cook": [10.0, 10.1, 9.9],
                "true_Sleep": [30.0, 30.0, 30.0],
                "pred_Sleep": [30.0, 30.1, 29.9],
            }
        )
        test_predictions = pd.DataFrame(
            {
                "user_id": ["u1"],
                "date": ["2026-01-04"],
                "true_Cook": [90.0],
                "pred_Cook": [10.0],
                "true_Sleep": [1.0],
                "pred_Sleep": [30.0],
            }
        )
        reference_daily = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u1"],
                "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                "Cook": [10.0, 11.0, 9.0, 10.0],
                "Sleep": [30.0, 31.0, 29.0, 30.0],
            }
        )
        scored_daily = pd.DataFrame(
            {
                "user_id": ["u1"],
                "date": ["2026-01-04"],
                "Cook": [90.0],
                "Sleep": [1.0],
            }
        )

        result = run_double_step_detection(
            train_predictions,
            test_predictions,
            reference_daily,
            scored_daily,
            p_value=0.5,
        )

        anomalies = result["anomalies"]
        self.assertTrue(bool(anomalies.loc[0, "is_zscore_anomaly"]))
        self.assertTrue(bool(anomalies.loc[0, "is_anomaly"]))
        self.assertGreaterEqual(anomalies.loc[0, "num_deviated_activities"], 1)


if __name__ == "__main__":
    unittest.main()

