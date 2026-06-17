import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.heads import NextDayPredictionHead
from src.training.finetune_personal import finetune_personalized_head


class FinetunePersonalTest(unittest.TestCase):
    def test_finetune_personalized_head_writes_outputs(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"] * 20,
                "date": pd.date_range("2026-03-01", periods=20).astype(str),
                "Cook": [float(i % 3) for i in range(20)],
                "Sleep": [30.0] * 20,
            }
        )
        config = _config(window_size=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path, head_path = _write_base_checkpoints(tmpdir)
            metrics = finetune_personalized_head(
                daily,
                user_id="R001",
                config=config,
                pretrained_encoder_path=encoder_path,
                pretrained_prediction_head_path=head_path,
                output_dir=Path(tmpdir) / "personalization",
            )

            user_dir = Path(tmpdir) / "personalization" / "R001"
            self.assertTrue((user_dir / "personalized_head.pt").exists())
            self.assertTrue((user_dir / "before_after_metrics.json").exists())
            self.assertTrue((user_dir / "personalized_predictions.csv").exists())
            self.assertTrue(metrics["encoder_frozen"])
            self.assertEqual(metrics["num_eval_windows"], 2)

    def test_not_enough_windows_raises(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"] * 6,
                "date": pd.date_range("2026-03-01", periods=6).astype(str),
                "Cook": [1.0] * 6,
                "Sleep": [30.0] * 6,
            }
        )
        config = _config(window_size=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path, head_path = _write_base_checkpoints(tmpdir)
            with self.assertRaises(ValueError):
                finetune_personalized_head(
                    daily,
                    user_id="R001",
                    config=config,
                    pretrained_encoder_path=encoder_path,
                    pretrained_prediction_head_path=head_path,
                    output_dir=Path(tmpdir) / "personalization",
                )


def _config(window_size: int):
    return {
        "data": {
            "personalization_days": 30,
            "window_size": window_size,
            "validation_windows": 2,
            "min_train_windows": 3,
        },
        "model": {
            "hidden_dim": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "bidirectional": False,
            "personalized_head_hidden_dim": 4,
            "freeze_encoder": True,
        },
        "training": {
            "batch_size": 4,
            "epochs": 1,
            "learning_rate": 0.001,
        },
    }


def _write_base_checkpoints(tmpdir: str):
    encoder = AttentionRNNEncoder(input_dim=2, hidden_dim=8)
    head = NextDayPredictionHead(input_dim=8, output_dim=2)
    encoder_path = Path(tmpdir) / "encoder.pt"
    head_path = Path(tmpdir) / "prediction_head.pt"
    torch.save(encoder.state_dict(), encoder_path)
    torch.save(head.state_dict(), head_path)
    return encoder_path, head_path


if __name__ == "__main__":
    unittest.main()

