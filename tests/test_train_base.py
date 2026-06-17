import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_base import train_base_model


class TrainBaseTest(unittest.TestCase):
    def test_train_base_model_writes_outputs(self):
        dates = pd.date_range("2026-01-01", periods=34).astype(str)
        train = pd.DataFrame(
            {
                "user_id": ["u1"] * 20,
                "date": dates[:20],
                "Cook": [1.0] * 20,
                "Sleep": [30.0] * 20,
            }
        )
        test = pd.DataFrame(
            {
                "user_id": ["u1"] * 14,
                "date": dates[20:],
                "Cook": [2.0] * 14,
                "Sleep": [29.0] * 14,
            }
        )
        config = {
            "data": {"window_size": 15},
            "model": {
                "hidden_dim": 8,
                "num_layers": 1,
                "dropout": 0.0,
                "bidirectional": False,
            },
            "training": {
                "batch_size": 4,
                "epochs": 1,
                "learning_rate": 0.001,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = train_base_model(train, test, config, tmpdir)
            output_dir = Path(tmpdir)

            self.assertTrue((output_dir / "encoder.pt").exists())
            self.assertTrue((output_dir / "prediction_head.pt").exists())
            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue((output_dir / "train_predictions.csv").exists())
            self.assertTrue((output_dir / "predictions.csv").exists())
            self.assertEqual(metrics["num_test_windows"], 0)
            self.assertGreater(metrics["num_train_windows"], 0)


if __name__ == "__main__":
    unittest.main()
