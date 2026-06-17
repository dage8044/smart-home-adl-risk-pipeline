import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.paper_mse_audit import (
    audit_output_preactivations,
    audit_saved_predictions,
    evaluate_naive_baselines,
)


class PaperMSEAuditTest(unittest.TestCase):
    def test_rolling_mean_baseline_uses_only_input_window(self):
        rows = []
        for day in range(1, 7):
            rows.append(
                {
                    "user_id": "u1",
                    "date": f"2025-01-{day:02d}",
                    "A": float(day),
                }
            )
        train = pd.DataFrame(rows[:4])
        test = pd.DataFrame(rows[2:])

        metrics = evaluate_naive_baselines(
            train_df=train,
            test_df=test,
            window_size=3,
        )

        self.assertAlmostEqual(
            metrics["previous_day"]["mse"],
            1.0,
        )
        self.assertAlmostEqual(
            metrics["rolling_window_mean"]["mse"],
            2.25,
        )

    def test_prediction_audit_orders_activity_by_mse(self):
        frame = pd.DataFrame(
            {
                "true_A": [0.0, 2.0],
                "pred_A": [0.0, 0.0],
                "true_B": [1.0, 1.0],
                "pred_B": [0.0, 1.0],
            }
        )

        summary, activities = audit_saved_predictions(frame)

        self.assertEqual(activities.iloc[0]["activity"], "A")
        self.assertAlmostEqual(summary["mse"], 1.25)
        self.assertAlmostEqual(summary["prediction_zero_rate"], 0.75)
        self.assertTrue(np.isfinite(activities["mse"]).all())

    def test_preactivation_audit_detects_dead_output(self):
        summary, health = audit_output_preactivations(
            preactivations=np.array(
                [
                    [-1.0, 1.0],
                    [-2.0, -1.0],
                ]
            ),
            targets=np.array(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            ),
            feature_columns=["dead", "active"],
            output_bias=np.array([-0.5, 0.2]),
        )

        self.assertEqual(summary["always_zero_activity_count"], 1)
        self.assertEqual(summary["nonpositive_bias_count"], 1)
        self.assertTrue(health.iloc[0]["always_zero_prediction"])
        self.assertFalse(health.iloc[1]["always_zero_prediction"])
