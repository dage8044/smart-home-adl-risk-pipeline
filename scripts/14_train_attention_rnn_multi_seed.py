import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.window_dataset import DailyADLWindowDataset
from src.training.train_corrected_attention_rnn import (
    _model_output_health,
)
from src.training.train_paper_attention_rnn_keras import (
    build_paper_attention_rnn,
)
from src.utils.io import ensure_dir, load_yaml
from src.utils.metrics import mae, mse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/casas_paper_multi_seed_fixed.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    output_dir = ensure_dir(PROJECT_ROOT / config["paths"]["output_dir"])
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    feature_columns = [
        column
        for column in train_df.columns
        if column not in {"user_id", "date"}
    ]
    window_size = int(config["data"]["window_size"])
    train_dataset = DailyADLWindowDataset(
        train_df,
        window_size=window_size,
        feature_columns=feature_columns,
    )
    test_dataset = DailyADLWindowDataset(
        test_df,
        window_size=window_size,
        feature_columns=feature_columns,
    )
    training_config = config["training"]
    seeds = [int(seed) for seed in training_config["seeds"]]
    learning_rate = float(training_config["learning_rate"])
    output_bias = train_dataset.y.mean(axis=0)
    train_indices, validation_indices, purged_indices = (
        _build_validation_indices(
            metadata=train_dataset.metadata_frame(),
            validation_config=training_config.get("validation", {}),
            window_size=window_size,
        )
    )
    rows = []

    for seed in seeds:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_paper_attention_rnn(
            input_dim=len(feature_columns),
            input_timesteps=window_size - 1,
            model_config=config["model"],
            output_bias=output_bias,
        )
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=learning_rate,
                beta_1=float(training_config["beta1"]),
                beta_2=float(training_config["beta2"]),
                epsilon=float(training_config.get("epsilon", 1e-7)),
            ),
            loss="mse",
            metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
            jit_compile=False,
        )

        seed_dir = ensure_dir(output_dir / f"seed_{seed}")
        checkpoint_path = seed_dir / "best_model.keras"
        callbacks = []
        if len(validation_indices) > 0:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=False,
                    mode="min",
                )
            )
        started = time.perf_counter()
        history = model.fit(
            train_dataset.X[train_indices],
            train_dataset.y[train_indices],
            validation_data=(
                train_dataset.X[validation_indices],
                train_dataset.y[validation_indices],
            )
            if len(validation_indices) > 0
            else None,
            batch_size=int(training_config["batch_size"]),
            epochs=int(training_config["epochs"]),
            shuffle=bool(training_config.get("shuffle", True)),
            verbose=0,
            callbacks=callbacks,
        )
        training_seconds = time.perf_counter() - started
        best_epoch = _best_epoch(history)
        if checkpoint_path.exists():
            model = keras.models.load_model(checkpoint_path)
        predictions = np.asarray(
            model.predict(test_dataset.X, verbose=0),
            dtype=np.float32,
        )
        output_health, activity_health = _model_output_health(
            model=model,
            X=test_dataset.X,
            y=test_dataset.y,
            feature_columns=feature_columns,
        )
        row = {
            "seed": seed,
            "learning_rate": learning_rate,
            "epochs": int(training_config["epochs"]),
            "best_epoch": best_epoch,
            "train_windows": int(len(train_indices)),
            "validation_windows": int(len(validation_indices)),
            "purged_windows": int(len(purged_indices)),
            "test_mse": mse(test_dataset.y, predictions),
            "test_mae": mae(test_dataset.y, predictions),
            "prediction_zero_rate": output_health["prediction_zero_rate"],
            "target_zero_rate": output_health["target_zero_rate"],
            "dead_target_mass_fraction": output_health[
                "dead_target_mass_fraction"
            ],
            "training_seconds": training_seconds,
        }
        rows.append(row)
        pd.DataFrame(history.history).rename(
            columns={"loss": "train_mse", "mae": "train_mae"}
        ).to_csv(seed_dir / "history.csv", index_label="epoch")
        _prediction_frame(
            test_dataset,
            predictions,
            feature_columns,
        ).to_csv(seed_dir / "test_predictions.csv", index=False)
        activity_health.to_csv(
            seed_dir / "output_activity_health.csv",
            index=False,
        )
        model.save(seed_dir / "model.keras")
        model.save_weights(seed_dir / "model.weights.h5")

    run_metrics = pd.DataFrame(rows)
    run_metrics.to_csv(output_dir / "seed_metrics.csv", index=False)
    report = {
        "protocol": "fixed_split_multi_seed_attention_rnn",
        "test_used_for_selection": False,
        "selection_rule": "No seed is selected; report mean and standard deviation.",
        "training": {
            "learning_rate": learning_rate,
            "epochs": int(training_config["epochs"]),
            "batch_size": int(training_config["batch_size"]),
            "seeds": seeds,
            "output_bias_initializer": "train_target_mean",
            "checkpoint": (
                "best validation-loss model from train-only validation"
                if len(validation_indices) > 0
                else "last epoch model"
            ),
            "train_windows": int(len(train_indices)),
            "validation_windows": int(len(validation_indices)),
            "purged_windows": int(len(purged_indices)),
        },
        "test": {
            "windows": int(len(test_dataset)),
            "mse_mean": float(run_metrics["test_mse"].mean()),
            "mse_std": float(run_metrics["test_mse"].std(ddof=0)),
            "mae_mean": float(run_metrics["test_mae"].mean()),
            "mae_std": float(run_metrics["test_mae"].std(ddof=0)),
            "rolling_window_mean_mse": mse(
                test_dataset.y,
                test_dataset.X.mean(axis=1),
            ),
            "rolling_window_mean_mae": mae(
                test_dataset.y,
                test_dataset.X.mean(axis=1),
            ),
        },
        "seed_results": rows,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    with (output_dir / "feature_order.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_columns, file, indent=2)

    print(
        "Multi-seed AttentionRNN complete: "
        f"MSE={report['test']['mse_mean']:.4f}"
        f"+/-{report['test']['mse_std']:.4f}, "
        f"MAE={report['test']['mae_mean']:.4f}"
        f"+/-{report['test']['mae_std']:.4f}"
    )


def _prediction_frame(
    dataset: DailyADLWindowDataset,
    predictions: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    output = dataset.metadata_frame().rename(
        columns={"target_date": "date"}
    )
    for index, feature in enumerate(feature_columns):
        output[f"true_{feature}"] = dataset.y[:, index]
        output[f"pred_{feature}"] = predictions[:, index]
    return output


def _build_validation_indices(
    metadata: pd.DataFrame,
    validation_config: dict,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not bool(validation_config.get("enabled", False)):
        sample_indices = np.arange(len(metadata), dtype=int)
        return sample_indices, np.empty(0, dtype=int), np.empty(0, dtype=int)

    fraction = float(validation_config.get("fraction", 0.2))
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    purge_gap = int(validation_config.get("purge_gap", window_size - 1))
    if purge_gap < 0:
        raise ValueError("validation purge_gap must be non-negative")

    indexed = metadata.copy()
    indexed["target_date"] = pd.to_datetime(
        indexed["target_date"],
        errors="raise",
    )
    indexed["window_index"] = np.arange(len(indexed), dtype=int)
    train_indices = []
    validation_indices = []
    purged_indices = []

    for _, user_frame in indexed.sort_values(
        ["user_id", "target_date", "window_index"]
    ).groupby("user_id", sort=False):
        user_indices = user_frame["window_index"].to_numpy(dtype=int)
        if len(user_indices) < 3:
            train_indices.extend(user_indices)
            continue
        validation_count = max(1, int(np.ceil(len(user_indices) * fraction)))
        validation_start = len(user_indices) - validation_count
        train_end = max(0, validation_start - purge_gap)
        if train_end == 0:
            train_end = max(1, validation_start)
        train_indices.extend(user_indices[:train_end])
        purged_indices.extend(user_indices[train_end:validation_start])
        validation_indices.extend(user_indices[validation_start:])

    if not train_indices or not validation_indices:
        raise ValueError("Train-only validation split is empty")
    return (
        np.asarray(sorted(train_indices), dtype=int),
        np.asarray(sorted(validation_indices), dtype=int),
        np.asarray(sorted(purged_indices), dtype=int),
    )


def _best_epoch(history) -> int:
    validation_loss = history.history.get("val_loss")
    if not validation_loss:
        return len(history.history["loss"])
    return int(np.argmin(np.asarray(validation_loss, dtype=float)) + 1)


if __name__ == "__main__":
    main()
