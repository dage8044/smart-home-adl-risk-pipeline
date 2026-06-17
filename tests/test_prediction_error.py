import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly.prediction_error import compute_prediction_errors


class PredictionErrorTest(unittest.TestCase):
    def test_compute_prediction_errors(self):
        predictions = pd.DataFrame(
            {
                "user_id": ["u1"],
                "date": ["2026-01-01"],
                "true_Cook": [10.0],
                "pred_Cook": [7.0],
                "true_Sleep": [30.0],
                "pred_Sleep": [31.0],
            }
        )

        summary, activity = compute_prediction_errors(predictions)

        self.assertAlmostEqual(summary.loc[0, "mae"], 2.0)
        self.assertAlmostEqual(summary.loc[0, "mse"], 5.0)
        self.assertEqual(len(activity), 2)


if __name__ == "__main__":
    unittest.main()

