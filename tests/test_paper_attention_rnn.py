import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.paper_attention_rnn import PaperAttentionRNN


class PaperAttentionRNNTest(unittest.TestCase):
    def test_reported_architecture_forward_shape(self):
        model = PaperAttentionRNN(
            input_dim=41,
            lstm_hidden_dim=61,
            ff_hidden_dim=13,
            ff_layers=3,
            dropout=0.04,
        )
        prediction, attention = model(torch.randn(4, 14, 41))

        self.assertEqual(tuple(prediction.shape), (4, 41))
        self.assertEqual(tuple(attention.shape), (4, 14, 14))
        self.assertTrue(torch.all(prediction >= 0))
        self.assertTrue(
            torch.allclose(
                attention.sum(dim=-1),
                torch.ones(4, 14),
                atol=1e-6,
            )
        )

    def test_architecture_has_two_lstm_and_three_total_ff_layers(self):
        model = PaperAttentionRNN(input_dim=41)
        linear_layers = [
            layer
            for layer in model.prediction_head.network
            if isinstance(layer, torch.nn.Linear)
        ]

        self.assertIsInstance(model.encoder.first_lstm, torch.nn.LSTM)
        self.assertIsInstance(model.encoder.second_lstm, torch.nn.LSTM)
        self.assertEqual(len(linear_layers), 3)
        self.assertEqual(
            [layer.out_features for layer in linear_layers],
            [13, 13, 41],
        )


if __name__ == "__main__":
    unittest.main()
