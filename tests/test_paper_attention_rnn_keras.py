import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_paper_attention_rnn_keras import (
    build_cross_validation_folds,
    build_paper_attention_rnn,
)


class PaperAttentionRNNKerasTest(unittest.TestCase):
    def test_three_fold_split_is_complete_disjoint_and_reproducible(self):
        training_config = {
            "folds": 3,
            "cross_validation": {
                "splitter": "kfold",
                "shuffle": True,
                "random_state": 42,
            },
        }
        folds = build_cross_validation_folds(11, training_config)
        repeated = build_cross_validation_folds(11, training_config)

        self.assertEqual(len(folds), 3)
        validation_counts = np.zeros(11, dtype=int)
        for fold, repeated_fold in zip(
            folds,
            repeated,
        ):
            train_indices = fold.train_indices
            validation_indices = fold.validation_indices
            self.assertEqual(
                len(np.intersect1d(train_indices, validation_indices)),
                0,
            )
            self.assertEqual(
                sorted(np.concatenate([train_indices, validation_indices])),
                list(range(11)),
            )
            validation_counts[validation_indices] += 1
            self.assertTrue(
                np.array_equal(
                    train_indices,
                    repeated_fold.train_indices,
                )
            )
            self.assertTrue(
                np.array_equal(
                    validation_indices,
                    repeated_fold.validation_indices,
                )
            )

        self.assertTrue(np.array_equal(validation_counts, np.ones(11)))

    def test_non_shuffled_fold_validation_blocks_are_contiguous(self):
        folds = build_cross_validation_folds(
            11,
            {
                "folds": 3,
                "cross_validation": {
                    "splitter": "kfold",
                    "shuffle": False,
                },
            },
        )

        expected_validation_indices = [
            np.array([0, 1, 2, 3]),
            np.array([4, 5, 6, 7]),
            np.array([8, 9, 10]),
        ]
        for fold, expected in zip(
            folds,
            expected_validation_indices,
        ):
            self.assertTrue(
                np.array_equal(fold.validation_indices, expected)
            )

    def test_purged_temporal_folds_are_forward_only_and_remove_overlap(self):
        metadata = pd.DataFrame(
            {
                "user_id": ["u1"] * 12 + ["u2"] * 12,
                "target_date": pd.date_range(
                    "2025-01-01",
                    periods=12,
                ).astype(str).tolist()
                * 2,
            }
        )
        folds = build_cross_validation_folds(
            len(metadata),
            {
                "folds": 3,
                "cross_validation": {
                    "splitter": "purged_temporal",
                    "initial_train_fraction": 0.5,
                    "purge_gap": 2,
                },
            },
            metadata=metadata,
            window_size=3,
        )

        self.assertEqual(len(folds), 3)
        for fold_index, fold in enumerate(folds):
            for user_offset in (0, 12):
                train = fold.train_indices[
                    (fold.train_indices >= user_offset)
                    & (fold.train_indices < user_offset + 12)
                ] - user_offset
                validation = fold.validation_indices[
                    (fold.validation_indices >= user_offset)
                    & (fold.validation_indices < user_offset + 12)
                ] - user_offset
                purged = fold.purged_indices[
                    (fold.purged_indices >= user_offset)
                    & (fold.purged_indices < user_offset + 12)
                ] - user_offset

                self.assertGreater(len(train), 0)
                self.assertGreater(len(validation), 0)
                self.assertEqual(
                    int(validation.min()) - int(train.max()),
                    3,
                )
                self.assertEqual(len(purged), 2)
                self.assertTrue(
                    np.all(train < validation.min())
                )

            all_partitions = np.concatenate(
                [
                    fold.train_indices,
                    fold.purged_indices,
                    fold.validation_indices,
                    fold.unused_indices,
                ]
            )
            self.assertEqual(
                sorted(all_partitions),
                list(range(len(metadata))),
            )
            self.assertEqual(len(np.unique(all_partitions)), len(metadata))

    def test_purged_temporal_fold_keeps_short_user_history_assigned(self):
        metadata = pd.DataFrame(
            {
                "user_id": ["long"] * 12 + ["short"] * 5,
                "target_date": (
                    pd.date_range("2025-01-01", periods=12).astype(str).tolist()
                    + pd.date_range(
                        "2025-01-01",
                        periods=5,
                    ).astype(str).tolist()
                ),
            }
        )
        folds = build_cross_validation_folds(
            len(metadata),
            {
                "folds": 3,
                "cross_validation": {
                    "splitter": "purged_temporal",
                    "initial_train_fraction": 0.8,
                    "purge_gap": 1,
                },
            },
            metadata=metadata,
            window_size=2,
        )

        for fold in folds:
            all_partitions = np.concatenate(
                [
                    fold.train_indices,
                    fold.purged_indices,
                    fold.validation_indices,
                    fold.unused_indices,
                ]
            )
            self.assertEqual(
                sorted(all_partitions),
                list(range(len(metadata))),
            )
            self.assertEqual(len(np.unique(all_partitions)), len(metadata))

    def test_reported_architecture_output_shape_and_relu(self):
        model = build_paper_attention_rnn(
            input_dim=41,
            input_timesteps=14,
            model_config={
                "lstm_layers": 2,
                "lstm_hidden_dim": 61,
                "ff_layers": 3,
                "ff_hidden_dim": 13,
                "dropout": 0.04,
            },
        )
        prediction = np.asarray(model(
            np.random.default_rng(42).normal(size=(2, 14, 41)).astype("float32")
        ))

        self.assertEqual(prediction.shape, (2, 41))
        self.assertTrue(np.all(prediction >= 0))
        self.assertEqual(
            [
                layer.name
                for layer in model.layers
                if isinstance(layer, keras.layers.LSTM)
            ],
            ["lstm_1", "lstm_2"],
        )
        self.assertEqual(
            len([layer for layer in model.layers if layer.name.startswith("ff_")]),
            4,
        )

    def test_attention_returns_normalized_scores_for_each_query_day(self):
        model = build_paper_attention_rnn(
            input_dim=41,
            input_timesteps=14,
            model_config={
                "lstm_layers": 2,
                "lstm_hidden_dim": 61,
                "ff_layers": 3,
                "ff_hidden_dim": 13,
                "dropout": 0.04,
            },
        )
        attention_layer = model.get_layer("temporal_attention")
        attention_model = keras.Model(
            model.input,
            attention_layer.output[1],
        )
        values = np.random.default_rng(7).normal(
            size=(3, 14, 41)
        ).astype("float32")
        weights = np.asarray(attention_model(values))

        self.assertEqual(weights.shape, (3, 14, 14))
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(
            np.allclose(weights.sum(axis=-1), np.ones((3, 14)), atol=1e-6)
        )

    def test_model_with_attention_can_be_saved_and_loaded(self):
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
        )
        values = np.ones((2, 4, 3), dtype="float32")
        expected = np.asarray(model(values))

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.keras"
            model.save(model_path)
            loaded = keras.models.load_model(model_path)
            actual = np.asarray(loaded(values))

        self.assertTrue(np.allclose(actual, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
