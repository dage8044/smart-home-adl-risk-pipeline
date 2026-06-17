import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.training.finetune_emergency import finetune_emergency_model


class FinetuneEmergencyTest(unittest.TestCase):
    def test_finetune_emergency_writes_outputs(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"] * 20,
                "date": pd.date_range("2026-03-01", periods=20).astype(str),
                "Cook": [1.0] * 20,
                "Sleep": [30.0] * 20,
            }
        )
        events = pd.DataFrame(
            {
                "user_id": ["R001"],
                "event_date": ["2026-03-20"],
                "event_type": ["unknown"],
                "data_start_date": ["2026-03-10"],
                "data_end_date": ["2026-03-19"],
            }
        )
        config = {
            "data": {
                "window_size": 5,
                "pre_event_days": 30,
                "exclude_post_event": True,
            },
            "model": {
                "hidden_dim": 8,
                "num_layers": 1,
                "dropout": 0.0,
                "bidirectional": False,
                "emergency_head_hidden_dim": 4,
                "freeze_encoder": True,
            },
            "training": {
                "batch_size": 4,
                "epochs": 1,
                "learning_rate": 0.001,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path = Path(tmpdir) / "encoder.pt"
            output_dir = Path(tmpdir) / "out"
            encoder = AttentionRNNEncoder(input_dim=2, hidden_dim=8)
            torch.save(encoder.state_dict(), encoder_path)

            metrics = finetune_emergency_model(daily, events, config, encoder_path, output_dir)

            self.assertTrue((output_dir / "emergency_head.pt").exists())
            self.assertTrue((output_dir / "risk_scores.csv").exists())
            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue(metrics["encoder_frozen"])
            self.assertGreater(metrics["num_positive"], 0)


if __name__ == "__main__":
    unittest.main()

