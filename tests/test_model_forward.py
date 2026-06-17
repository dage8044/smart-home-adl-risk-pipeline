import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.base_predictor import BaseADLPredictor


class ModelForwardTest(unittest.TestCase):
    def test_forward_shapes(self):
        model = BaseADLPredictor(input_dim=3, hidden_dim=8)
        X = torch.randn(4, 14, 3)

        prediction, attention_weights = model(X)

        self.assertEqual(tuple(prediction.shape), (4, 3))
        self.assertEqual(tuple(attention_weights.shape), (4, 14))
        self.assertTrue(torch.all(prediction >= 0))


if __name__ == "__main__":
    unittest.main()

