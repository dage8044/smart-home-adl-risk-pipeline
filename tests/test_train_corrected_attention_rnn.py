import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


os.environ.setdefault("KERAS_BACKEND", "tensorflow")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_corrected_attention_rnn import (
    _summarize_candidates,
)
from src.training.train_paper_attention_rnn_keras import (
    build_paper_attention_rnn,
)


class CorrectedAttentionRNNTest(unittest.TestCase):
    def test_output_bias_initializer_uses_provided_values(self):
        bias = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        model = build_paper_attention_rnn(
            input_dim=3,
            input_timesteps=4,
            model_config={
                "lstm_layers": 2,
                "lstm_hidden_dim": 5,
                "ff_layers": 1,
                "ff_hidden_dim": 4,
                "dropout": 0.0,
            },
            output_bias=bias,
        )

        actual = np.asarray(model.get_layer("next_day_adl").bias)

        self.assertTrue(np.allclose(actual, bias))

    def test_candidate_gate_rejects_dead_outputs(self):
        fold_metrics = pd.DataFrame(
            [
                {
                    "learning_rate": 0.1,
                    "validation_mse": 3.0,
                    "validation_mae": 1.0,
                    "best_epoch": 10,
                    "trained_epochs": 80,
                    "zero_rate_excess": 0.30,
                    "always_zero_activity_count": 10,
                    "dead_relevant_activity_count": 10,
                    "dead_target_mass_fraction": 0.30,
                },
                {
                    "learning_rate": 0.1,
                    "validation_mse": 4.0,
                    "validation_mae": 1.0,
                    "best_epoch": 12,
                    "trained_epochs": 80,
                    "zero_rate_excess": 0.20,
                    "always_zero_activity_count": 8,
                    "dead_relevant_activity_count": 8,
                    "dead_target_mass_fraction": 0.20,
                },
                {
                    "learning_rate": 0.01,
                    "validation_mse": 5.0,
                    "validation_mae": 1.0,
                    "best_epoch": 20,
                    "trained_epochs": 80,
                    "zero_rate_excess": 0.05,
                    "always_zero_activity_count": 1,
                    "dead_relevant_activity_count": 1,
                    "dead_target_mass_fraction": 0.01,
                },
                {
                    "learning_rate": 0.01,
                    "validation_mse": 4.5,
                    "validation_mae": 1.0,
                    "best_epoch": 22,
                    "trained_epochs": 80,
                    "zero_rate_excess": 0.04,
                    "always_zero_activity_count": 2,
                    "dead_relevant_activity_count": 2,
                    "dead_target_mass_fraction": 0.02,
                },
            ]
        )

        summary = _summarize_candidates(
            fold_metrics,
            {
                "max_dead_target_mass_fraction": 0.05,
                "max_zero_rate_excess": 0.15,
            },
        ).set_index("learning_rate")

        self.assertFalse(bool(summary.loc[0.1, "eligible"]))
        self.assertTrue(bool(summary.loc[0.01, "eligible"]))


if __name__ == "__main__":
    unittest.main()
