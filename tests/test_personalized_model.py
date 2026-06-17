import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.personalized_model import PersonalizedADLPredictor


class PersonalizedModelTest(unittest.TestCase):
    def test_forward_shape_and_encoder_freeze(self):
        encoder = AttentionRNNEncoder(input_dim=2, hidden_dim=8)
        model = PersonalizedADLPredictor(encoder, output_dim=2, head_hidden_dim=4)
        X = torch.randn(3, 4, 2)

        prediction, attention = model(X)

        self.assertEqual(tuple(prediction.shape), (3, 2))
        self.assertEqual(tuple(attention.shape), (3, 4))
        self.assertTrue(torch.all(prediction >= 0))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.encoder.parameters()))


if __name__ == "__main__":
    unittest.main()

