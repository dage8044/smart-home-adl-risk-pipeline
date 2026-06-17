import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold

from src.data.window_dataset import DailyADLWindowDataset
from src.utils.io import ensure_dir
from src.utils.metrics import mae, mse


@dataclass(frozen=True)
class CrossValidationFold:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    purged_indices: np.ndarray
    unused_indices: np.ndarray


def build_paper_attention_rnn(
    input_dim: int,
    input_timesteps: int,
    model_config: dict,
    output_bias: np.ndarray | None = None,
):
    """Build the paper-reported two-LSTM AttentionRNN in Keras."""
    if int(model_config["lstm_layers"]) != 2:
        raise ValueError("Paper AttentionRNN requires exactly two LSTM layers")

    hidden_dim = int(model_config["lstm_hidden_dim"])
    ff_hidden_dim = int(model_config["ff_hidden_dim"])
    dropout = float(model_config["dropout"])

    inputs = keras.Input(
        shape=(input_timesteps, input_dim),
        name="daily_adl_sequence",
    )
    first_lstm = keras.layers.LSTM(
        hidden_dim,
        return_sequences=True,
        name="lstm_1",
    )(inputs)
    first_lstm = keras.layers.Dropout(
        dropout,
        name="lstm_1_dropout",
    )(first_lstm)
    attended, _ = keras.layers.Attention(
        use_scale=False,
        score_mode="dot",
        name="temporal_attention",
    )(
        [first_lstm, first_lstm],
        return_attention_scores=True,
    )
    features = keras.layers.LSTM(
        hidden_dim,
        name="lstm_2",
    )(attended)
    features = keras.layers.Dropout(
        dropout,
        name="lstm_2_dropout",
    )(features)

    x = features
    hidden_layers = int(model_config["ff_layers"]) - 1
    if hidden_layers < 0:
        raise ValueError("ff_layers must include at least the output layer")
    for layer_index in range(hidden_layers):
        x = keras.layers.Dense(
            ff_hidden_dim,
            activation="relu",
            name=f"ff_{layer_index + 1}",
        )(x)
        x = keras.layers.Dropout(
            dropout,
            name=f"ff_dropout_{layer_index + 1}",
        )(x)
    outputs = keras.layers.Dense(
        input_dim,
        activation="relu",
        bias_initializer=(
            keras.initializers.Constant(output_bias)
            if output_bias is not None
            else "zeros"
        ),
        name="next_day_adl",
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="paper_attention_rnn")


def train_paper_attention_rnn_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
    output_dir: str | Path,
) -> dict[str, object]:
    """Train three K-fold models and evaluate each on the fixed future test set."""
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("This reproduction requires KERAS_BACKEND=tensorflow")

    feature_columns = [
        column for column in train_df.columns if column not in {"user_id", "date"}
    ]
    if not feature_columns:
        raise ValueError("No feature columns found for paper AttentionRNN training")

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
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Train and test datasets must both contain windows")

    training_config = config["training"]
    folds = build_cross_validation_folds(
        num_samples=len(train_dataset),
        training_config=training_config,
        metadata=train_dataset.metadata_frame(),
        window_size=window_size,
    )

    output_path = ensure_dir(output_dir)
    fold_results = []
    base_seed = int(config.get("seed", 42))

    for fold_index, fold in enumerate(
        folds,
        start=1,
    ):
        train_indices = fold.train_indices
        validation_indices = fold.validation_indices
        fold_seed = base_seed + fold_index - 1
        keras.backend.clear_session()
        keras.utils.set_random_seed(fold_seed)

        model = build_paper_attention_rnn(
            input_dim=len(feature_columns),
            input_timesteps=window_size - 1,
            model_config=config["model"],
        )
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=float(training_config["learning_rate"]),
                beta_1=float(training_config["beta1"]),
                beta_2=float(training_config["beta2"]),
                epsilon=float(training_config.get("epsilon", 1e-7)),
            ),
            loss="mse",
            metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
            jit_compile=False,
        )

        fold_dir = ensure_dir(output_path / f"fold_{fold_index}")
        start = time.perf_counter()
        history = model.fit(
            train_dataset.X[train_indices],
            train_dataset.y[train_indices],
            validation_data=(
                train_dataset.X[validation_indices],
                train_dataset.y[validation_indices],
            ),
            batch_size=int(training_config["batch_size"]),
            epochs=int(training_config["epochs"]),
            shuffle=True,
            verbose=0,
        )
        training_seconds = time.perf_counter() - start

        validation_predictions, validation_prediction_seconds = _predict(
            model,
            train_dataset.X[validation_indices],
        )
        validation_metrics = {
            "mse": mse(
                train_dataset.y[validation_indices],
                validation_predictions,
            ),
            "mae": mae(
                train_dataset.y[validation_indices],
                validation_predictions,
            ),
        }
        test_predictions, test_prediction_seconds = _predict(
            model,
            test_dataset.X,
        )
        test_metrics = {
            "mse": mse(test_dataset.y, test_predictions),
            "mae": mae(test_dataset.y, test_predictions),
        }
        _history_frame(history).to_csv(fold_dir / "history.csv", index=False)
        _indexed_prediction_frame(
            train_dataset,
            validation_indices,
            validation_predictions,
            feature_columns,
        ).to_csv(fold_dir / "validation_predictions.csv", index=False)
        _prediction_frame(
            test_dataset,
            test_predictions,
            feature_columns,
        ).to_csv(fold_dir / "test_predictions.csv", index=False)
        _fold_assignment_frame(
            train_dataset,
            fold,
            fold_index,
        ).to_csv(fold_dir / "fold_assignment.csv", index=False)
        model.save(fold_dir / "model.keras")
        model.save_weights(fold_dir / "model.weights.h5")

        fold_result = {
            "fold": fold_index,
            "seed": fold_seed,
            "epochs": int(training_config["epochs"]),
            "num_fold_train_windows": int(len(train_indices)),
            "num_validation_windows": int(len(validation_indices)),
            "num_purged_windows": int(len(fold.purged_indices)),
            "num_future_unused_windows": int(len(fold.unused_indices)),
            "num_test_windows": int(len(test_dataset)),
            "validation_mse": validation_metrics["mse"],
            "validation_mae": validation_metrics["mae"],
            "test_mse": test_metrics["mse"],
            "test_mae": test_metrics["mae"],
            "training_seconds": training_seconds,
            "validation_prediction_seconds": validation_prediction_seconds,
            "test_prediction_seconds": test_prediction_seconds,
            "device": _model_device(model),
        }
        with (fold_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(fold_result, file, indent=2)
        fold_results.append(fold_result)

    selected_fold = min(
        fold_results,
        key=lambda result: float(result["validation_mse"]),
    )
    retained_dir = output_path / f"fold_{selected_fold['fold']}"
    shutil.copy2(retained_dir / "model.keras", output_path / "model.keras")
    shutil.copy2(
        retained_dir / "model.weights.h5",
        output_path / "model.weights.h5",
    )
    shutil.copy2(
        retained_dir / "test_predictions.csv",
        output_path / "predictions.csv",
    )

    summary = _summarize(
        fold_results=fold_results,
        selected_fold=selected_fold,
        config=config,
        feature_columns=feature_columns,
        num_train_windows=len(train_dataset),
        num_test_windows=len(test_dataset),
    )
    with (output_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    with (output_path / "feature_order.json").open("w", encoding="utf-8") as file:
        json.dump(feature_columns, file, indent=2)
    pd.DataFrame(fold_results).to_csv(
        output_path / "fold_metrics.csv",
        index=False,
    )
    return summary


def build_cross_validation_folds(
    num_samples: int,
    training_config: dict,
    metadata: pd.DataFrame | None = None,
    window_size: int | None = None,
) -> list[CrossValidationFold]:
    if num_samples < 3:
        raise ValueError("At least three training windows are required")

    n_splits = int(training_config.get("folds", 3))
    cv_config = training_config.get("cross_validation", {})
    splitter = str(cv_config.get("splitter", "kfold"))
    if n_splits < 2 or n_splits > num_samples:
        raise ValueError("folds must be between 2 and the number of samples")

    if splitter == "purged_temporal":
        return _build_purged_temporal_folds(
            num_samples=num_samples,
            n_splits=n_splits,
            cv_config=cv_config,
            metadata=metadata,
            window_size=window_size,
        )
    if splitter != "kfold":
        raise ValueError(f"Unsupported cross-validation splitter: {splitter}")

    shuffle = bool(cv_config.get("shuffle", True))
    random_state = (
        int(cv_config.get("random_state", 42))
        if shuffle
        else None
    )
    splitter_object = KFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )
    sample_indices = np.arange(num_samples)
    return [
        CrossValidationFold(
            train_indices=train_indices.astype(int),
            validation_indices=validation_indices.astype(int),
            purged_indices=np.empty(0, dtype=int),
            unused_indices=np.empty(0, dtype=int),
        )
        for train_indices, validation_indices in splitter_object.split(
            sample_indices
        )
    ]


def _build_purged_temporal_folds(
    num_samples: int,
    n_splits: int,
    cv_config: dict,
    metadata: pd.DataFrame | None,
    window_size: int | None,
) -> list[CrossValidationFold]:
    if metadata is None:
        raise ValueError("purged_temporal requires window metadata")
    if len(metadata) != num_samples:
        raise ValueError("Window metadata length must match num_samples")
    required = {"user_id", "target_date"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(
            f"Window metadata is missing required columns: {sorted(missing)}"
        )

    initial_train_fraction = float(
        cv_config.get("initial_train_fraction", 0.6)
    )
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be between 0 and 1")
    default_purge_gap = (window_size - 1) if window_size is not None else 0
    purge_gap = int(cv_config.get("purge_gap", default_purge_gap))
    if purge_gap < 0:
        raise ValueError("purge_gap must be non-negative")

    indexed = metadata.copy()
    indexed["window_index"] = np.arange(num_samples)
    indexed["target_date"] = pd.to_datetime(
        indexed["target_date"],
        errors="raise",
    )
    fold_parts = [
        {
            "train": [],
            "validation": [],
            "purged": [],
            "unused": [],
        }
        for _ in range(n_splits)
    ]

    grouped = indexed.sort_values(
        ["user_id", "target_date", "window_index"]
    ).groupby("user_id", sort=False)
    for _, user_frame in grouped:
        user_indices = user_frame["window_index"].to_numpy(dtype=int)
        num_user_windows = len(user_indices)
        validation_start = int(
            np.floor(num_user_windows * initial_train_fraction)
        )
        validation_start = min(
            max(validation_start, 1),
            num_user_windows - 1,
        )
        validation_blocks = np.array_split(
            np.arange(validation_start, num_user_windows),
            n_splits,
        )

        for fold_index, validation_positions in enumerate(validation_blocks):
            if len(validation_positions) == 0:
                fold_parts[fold_index]["train"].extend(user_indices)
                continue
            first_validation_position = int(validation_positions[0])
            last_validation_position = int(validation_positions[-1])
            train_end = max(0, first_validation_position - purge_gap)

            fold_parts[fold_index]["train"].extend(
                user_indices[:train_end]
            )
            fold_parts[fold_index]["purged"].extend(
                user_indices[train_end:first_validation_position]
            )
            fold_parts[fold_index]["validation"].extend(
                user_indices[validation_positions]
            )
            fold_parts[fold_index]["unused"].extend(
                user_indices[last_validation_position + 1 :]
            )

    folds = []
    for fold_index, parts in enumerate(fold_parts, start=1):
        train_indices = np.asarray(sorted(parts["train"]), dtype=int)
        validation_indices = np.asarray(
            sorted(parts["validation"]),
            dtype=int,
        )
        if len(train_indices) == 0 or len(validation_indices) == 0:
            raise ValueError(
                f"Purged temporal fold {fold_index} has an empty "
                "train or validation partition"
            )
        folds.append(
            CrossValidationFold(
                train_indices=train_indices,
                validation_indices=validation_indices,
                purged_indices=np.asarray(
                    sorted(parts["purged"]),
                    dtype=int,
                ),
                unused_indices=np.asarray(
                    sorted(parts["unused"]),
                    dtype=int,
                ),
            )
        )
    return folds


def _predict(model, X: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    predictions = np.asarray(model.predict(X, verbose=0), dtype=np.float32)
    return predictions, time.perf_counter() - start


def _history_frame(history) -> pd.DataFrame:
    frame = pd.DataFrame(history.history)
    frame.insert(0, "epoch", np.arange(1, len(frame) + 1))
    return frame.rename(
        columns={
            "loss": "train_mse",
            "mae": "train_mae",
            "val_loss": "validation_mse",
            "val_mae": "validation_mae",
        }
    )


def _prediction_frame(
    dataset: DailyADLWindowDataset,
    predictions: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    output = dataset.metadata_frame().rename(columns={"target_date": "date"})
    for index, feature in enumerate(feature_columns):
        output[f"true_{feature}"] = dataset.y[:, index]
        output[f"pred_{feature}"] = predictions[:, index]
    return output


def _indexed_prediction_frame(
    dataset: DailyADLWindowDataset,
    indices: np.ndarray,
    predictions: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    output = dataset.metadata_frame().iloc[indices].reset_index(drop=True)
    output = output.rename(columns={"target_date": "date"})
    output.insert(0, "window_index", indices)
    for feature_index, feature in enumerate(feature_columns):
        output[f"true_{feature}"] = dataset.y[indices, feature_index]
        output[f"pred_{feature}"] = predictions[:, feature_index]
    return output


def _fold_assignment_frame(
    dataset: DailyADLWindowDataset,
    fold: CrossValidationFold,
    fold_index: int,
) -> pd.DataFrame:
    metadata = dataset.metadata_frame().rename(
        columns={"target_date": "date"}
    )
    partition_indices = {
        "train": fold.train_indices,
        "purged": fold.purged_indices,
        "validation": fold.validation_indices,
        "future_unused": fold.unused_indices,
    }
    frames = []
    for partition, indices in partition_indices.items():
        if len(indices) == 0:
            continue
        frame = metadata.iloc[indices].copy()
        frame.insert(0, "window_index", indices)
        frame["partition"] = partition
        frames.append(frame)
    output = pd.concat(frames, ignore_index=True)
    output.insert(0, "fold", fold_index)
    return output.sort_values("window_index").reset_index(drop=True)


def _model_device(model) -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return gpus[0].name if gpus else "CPU"


def _summarize(
    fold_results: list[dict[str, object]],
    selected_fold: dict[str, object],
    config: dict,
    feature_columns: list[str],
    num_train_windows: int,
    num_test_windows: int,
) -> dict[str, object]:
    test_mse_values = np.asarray(
        [row["test_mse"] for row in fold_results]
    )
    test_mae_values = np.asarray(
        [row["test_mae"] for row in fold_results]
    )
    validation_mse_values = np.asarray(
        [row["validation_mse"] for row in fold_results]
    )
    validation_mae_values = np.asarray(
        [row["validation_mae"] for row in fold_results]
    )
    cv_config = config["training"].get("cross_validation", {})
    cv_splitter = str(cv_config.get("splitter", "kfold"))
    cv_shuffle = (
        bool(cv_config.get("shuffle", True))
        if cv_splitter == "kfold"
        else False
    )
    cv_random_state = (
        int(cv_config.get("random_state", 42))
        if cv_shuffle
        else None
    )
    kfold_assumption = (
        "The paper does not publish fold indices. Standard shuffled KFold "
        f"with random_state {cv_random_state} is applied only to training "
        "windows."
        if cv_shuffle
        else (
            "The paper does not publish fold indices. Standard non-shuffled "
            "KFold is applied to the user-and-date ordered training windows."
        )
    )
    fold_assumption = (
        "The paper does not publish fold indices. User-wise expanding "
        "temporal folds are used, validation-future windows are excluded "
        "from training, and overlapping windows immediately before each "
        "validation block are purged."
        if cv_splitter == "purged_temporal"
        else kfold_assumption
    )
    cross_validation = {
        "splitter": cv_splitter,
        "shuffle": cv_shuffle,
        "random_state": cv_random_state,
        "scope": "training_windows_only",
    }
    if cv_splitter == "purged_temporal":
        cross_validation.update(
            {
                "strategy": "user_wise_expanding_window",
                "initial_train_fraction": float(
                    cv_config.get("initial_train_fraction", 0.6)
                ),
                "purge_gap": int(
                    cv_config.get(
                        "purge_gap",
                        int(config["data"]["window_size"]) - 1,
                    )
                ),
                "future_validation_windows_in_train": False,
            }
        )
    return {
        "protocol": (
            "paper_parameter_keras_three_fold_purged_temporal"
            if cv_splitter == "purged_temporal"
            else "paper_parameter_keras_three_fold_cross_validation"
        ),
        "framework": {
            "name": "Keras",
            "version": keras.__version__,
            "backend": keras.backend.backend(),
            "tensorflow_version": tf.__version__,
        },
        "architecture": {
            "lstm_layers": int(config["model"]["lstm_layers"]),
            "lstm_hidden_dim": int(config["model"]["lstm_hidden_dim"]),
            "attention_position": "dot_product_self_attention_between_lstm_layers",
            "ff_layers_including_output": int(config["model"]["ff_layers"]),
            "ff_hidden_layers": int(config["model"]["ff_layers"]) - 1,
            "ff_hidden_dim": int(config["model"]["ff_hidden_dim"]),
            "dropout": float(config["model"]["dropout"]),
            "output_activation": "relu",
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": float(config["training"]["learning_rate"]),
            "beta1": float(config["training"]["beta1"]),
            "beta2": float(config["training"]["beta2"]),
            "epsilon": float(config["training"].get("epsilon", 1e-7)),
            "loss": "mse",
            "batch_size": int(config["training"]["batch_size"]),
            "epochs": int(config["training"]["epochs"]),
            "folds": int(config["training"].get("folds", 3)),
            "cross_validation": cross_validation,
        },
        "data": {
            "input_dim": len(feature_columns),
            "feature_order": feature_columns,
            "window_size": int(config["data"]["window_size"]),
            "input_timesteps": int(config["data"]["window_size"]) - 1,
            "num_train_windows": int(num_train_windows),
            "num_test_windows": int(num_test_windows),
        },
        "validation_mse_mean": float(validation_mse_values.mean()),
        "validation_mse_std": float(validation_mse_values.std()),
        "validation_mae_mean": float(validation_mae_values.mean()),
        "validation_mae_std": float(validation_mae_values.std()),
        "test_mse_mean": float(test_mse_values.mean()),
        "test_mse_std": float(test_mse_values.std()),
        "test_mae_mean": float(test_mae_values.mean()),
        "test_mae_std": float(test_mae_values.std()),
        "selected_fold": int(selected_fold["fold"]),
        "selection_rule": (
            "lowest validation MSE; fixed future test metrics are not used "
            "for model selection"
        ),
        "reproduction_assumptions": [
            fold_assumption,
            "The chronological 30% future test split is held out from fold "
            "construction, training, validation, and model selection.",
            "Figure 5 and the Vaswani reference are implemented with Keras "
            "dot-product self-attention between the two recurrent layers.",
            "The reported three feed-forward layers are interpreted as two "
            "13-unit hidden layers plus the required output layer.",
            "The reported dropout is applied after each LSTM output and each "
            "feed-forward hidden layer.",
        ],
        "fold_results": fold_results,
        "paper_reported_window_15": {
            "test_mse_mean": 4.38,
            "test_mse_std": 0.37,
            "test_mae_mean": 0.78,
            "test_mae_std": 0.04,
        },
    }
