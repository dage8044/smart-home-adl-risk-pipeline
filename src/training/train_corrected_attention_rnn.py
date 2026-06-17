import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from src.data.window_dataset import DailyADLWindowDataset
from src.training.paper_mse_audit import audit_output_preactivations
from src.training.train_paper_attention_rnn_keras import (
    build_cross_validation_folds,
    build_paper_attention_rnn,
)
from src.utils.io import ensure_dir
from src.utils.metrics import mae, mse


def train_corrected_attention_rnn(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
    output_dir: str | Path,
) -> dict[str, object]:
    """Select training settings on train folds, then test one final refit."""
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
    selection_config = training_config["selection"]
    folds = build_cross_validation_folds(
        num_samples=len(train_dataset),
        training_config=training_config,
        metadata=train_dataset.metadata_frame(),
        window_size=window_size,
    )
    output_path = ensure_dir(output_dir)
    fold_rows = []

    for learning_rate in selection_config["learning_rate_candidates"]:
        for fold_index, fold in enumerate(folds, start=1):
            seed = int(config.get("seed", 42)) + fold_index - 1
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            fold_bias = train_dataset.y[fold.train_indices].mean(axis=0)
            model = _build_compiled_model(
                config=config,
                input_dim=len(feature_columns),
                input_timesteps=window_size - 1,
                learning_rate=float(learning_rate),
                output_bias=fold_bias,
            )
            started = time.perf_counter()
            callbacks = _build_callbacks(training_config)
            history = model.fit(
                train_dataset.X[fold.train_indices],
                train_dataset.y[fold.train_indices],
                validation_data=(
                    train_dataset.X[fold.validation_indices],
                    train_dataset.y[fold.validation_indices],
                ),
                batch_size=int(training_config["batch_size"]),
                epochs=int(training_config["epochs"]),
                shuffle=bool(training_config.get("shuffle", True)),
                verbose=0,
                callbacks=callbacks,
            )
            training_seconds = time.perf_counter() - started
            validation_predictions = np.asarray(
                model.predict(
                    train_dataset.X[fold.validation_indices],
                    verbose=0,
                ),
                dtype=np.float32,
            )
            health, _ = _model_output_health(
                model=model,
                X=train_dataset.X[fold.validation_indices],
                y=train_dataset.y[fold.validation_indices],
                feature_columns=feature_columns,
            )
            fold_rows.append(
                {
                    "learning_rate": float(learning_rate),
                    "fold": fold_index,
                    "seed": seed,
                    "train_windows": int(len(fold.train_indices)),
                    "validation_windows": int(
                        len(fold.validation_indices)
                    ),
                    "validation_mse": mse(
                        train_dataset.y[fold.validation_indices],
                        validation_predictions,
                    ),
                    "validation_mae": mae(
                        train_dataset.y[fold.validation_indices],
                        validation_predictions,
                    ),
                    "best_epoch": _best_epoch(history),
                    "trained_epochs": len(history.history["loss"]),
                    "prediction_zero_rate": health[
                        "prediction_zero_rate"
                    ],
                    "target_zero_rate": health["target_zero_rate"],
                    "zero_rate_excess": (
                        health["prediction_zero_rate"]
                        - health["target_zero_rate"]
                    ),
                    "always_zero_activity_count": health[
                        "always_zero_activity_count"
                    ],
                    "dead_relevant_activity_count": health[
                        "dead_relevant_activity_count"
                    ],
                    "dead_target_mass_fraction": health[
                        "dead_target_mass_fraction"
                    ],
                    "nonpositive_bias_count": health[
                        "nonpositive_bias_count"
                    ],
                    "training_seconds": training_seconds,
                }
            )

    fold_metrics = pd.DataFrame(fold_rows)
    candidate_summary = _summarize_candidates(
        fold_metrics=fold_metrics,
        selection_config=selection_config,
    )
    fold_metrics.to_csv(
        output_path / "candidate_fold_metrics.csv",
        index=False,
    )
    candidate_summary.to_csv(
        output_path / "candidate_summary.csv",
        index=False,
    )
    eligible = candidate_summary[
        candidate_summary["eligible"]
    ].sort_values(
        ["validation_mse_mean", "learning_rate"],
        ascending=[True, True],
    )
    if eligible.empty:
        raise RuntimeError(
            "No learning-rate candidate passed the dead-output gate"
        )
    selected = eligible.iloc[0]
    selected_learning_rate = float(selected["learning_rate"])
    selected_epochs = _select_final_epochs(
        fold_metrics=fold_metrics,
        selected_learning_rate=selected_learning_rate,
        training_config=training_config,
    )

    keras.backend.clear_session()
    keras.utils.set_random_seed(int(config.get("seed", 42)))
    final_bias = train_dataset.y.mean(axis=0)
    final_model = _build_compiled_model(
        config=config,
        input_dim=len(feature_columns),
        input_timesteps=window_size - 1,
        learning_rate=selected_learning_rate,
        output_bias=final_bias,
    )
    started = time.perf_counter()
    history = final_model.fit(
        train_dataset.X,
        train_dataset.y,
        batch_size=int(training_config["batch_size"]),
        epochs=selected_epochs,
        shuffle=bool(training_config.get("shuffle", True)),
        verbose=0,
    )
    final_training_seconds = time.perf_counter() - started
    test_predictions = np.asarray(
        final_model.predict(test_dataset.X, verbose=0),
        dtype=np.float32,
    )
    output_health, activity_health = _model_output_health(
        model=final_model,
        X=test_dataset.X,
        y=test_dataset.y,
        feature_columns=feature_columns,
    )
    baseline_predictions = test_dataset.X.mean(axis=1)
    report = {
        "protocol": "train_only_cv_corrected_attention_rnn",
        "selection": {
            "test_used_during_selection": False,
            "selected_learning_rate": selected_learning_rate,
            "selection_metric": "mean validation MSE",
            "output_bias_initializer": "fold_train_target_mean",
            "selected_epochs": selected_epochs,
            "epoch_selection": str(
                training_config.get("final_epoch_strategy", "fixed")
            ),
            "dead_output_gate": {
                "max_dead_target_mass_fraction": float(
                    selection_config[
                        "max_dead_target_mass_fraction"
                    ]
                ),
                "max_zero_rate_excess": float(
                    selection_config["max_zero_rate_excess"]
                ),
            },
        },
        "training": {
            "epochs": int(training_config["epochs"]),
            "actual_final_epochs": selected_epochs,
            "batch_size": int(training_config["batch_size"]),
            "optimizer": "Adam",
            "final_refit_windows": int(len(train_dataset)),
            "final_training_seconds": final_training_seconds,
        },
        "test": {
            "windows": int(len(test_dataset)),
            "mse": mse(test_dataset.y, test_predictions),
            "mae": mae(test_dataset.y, test_predictions),
            "rolling_window_mean_mse": mse(
                test_dataset.y,
                baseline_predictions,
            ),
            "rolling_window_mean_mae": mae(
                test_dataset.y,
                baseline_predictions,
            ),
            "output_health": output_health,
        },
        "paper_reported": {
            "mse": 4.38,
            "mae": 0.78,
        },
    }

    _history_frame(history).to_csv(
        output_path / "final_history.csv",
        index=False,
    )
    _prediction_frame(
        test_dataset,
        test_predictions,
        feature_columns,
    ).to_csv(output_path / "final_predictions.csv", index=False)
    activity_health.to_csv(
        output_path / "output_activity_health.csv",
        index=False,
    )
    final_model.save(output_path / "model.keras")
    final_model.save_weights(output_path / "model.weights.h5")
    with (output_path / "feature_order.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_columns, file, indent=2)
    with (output_path / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)
    return report


def _build_compiled_model(
    config: dict,
    input_dim: int,
    input_timesteps: int,
    learning_rate: float,
    output_bias: np.ndarray,
):
    model = build_paper_attention_rnn(
        input_dim=input_dim,
        input_timesteps=input_timesteps,
        model_config=config["model"],
        output_bias=output_bias,
    )
    training_config = config["training"]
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
    return model


def _summarize_candidates(
    fold_metrics: pd.DataFrame,
    selection_config: dict,
) -> pd.DataFrame:
    summary = (
        fold_metrics.groupby("learning_rate", as_index=False)
        .agg(
            validation_mse_mean=("validation_mse", "mean"),
            validation_mse_std=("validation_mse", "std"),
            validation_mae_mean=("validation_mae", "mean"),
            validation_mae_std=("validation_mae", "std"),
            best_epoch_median=("best_epoch", "median"),
            best_epoch_mean=("best_epoch", "mean"),
            trained_epochs_mean=("trained_epochs", "mean"),
            zero_rate_excess_mean=("zero_rate_excess", "mean"),
            always_zero_activity_max=(
                "always_zero_activity_count",
                "max",
            ),
            dead_relevant_activity_max=(
                "dead_relevant_activity_count",
                "max",
            ),
            dead_target_mass_fraction_max=(
                "dead_target_mass_fraction",
                "max",
            ),
        )
    )
    summary["eligible"] = (
        summary["dead_target_mass_fraction_max"]
        <= float(
            selection_config["max_dead_target_mass_fraction"]
        )
    ) & (
        summary["zero_rate_excess_mean"]
        <= float(selection_config["max_zero_rate_excess"])
    )
    return summary


def _build_callbacks(training_config: dict) -> list[keras.callbacks.Callback]:
    early_stopping = training_config.get("early_stopping", {})
    if not bool(early_stopping.get("enabled", False)):
        return []
    return [
        keras.callbacks.EarlyStopping(
            monitor=str(early_stopping.get("monitor", "val_loss")),
            patience=int(early_stopping.get("patience", 100)),
            restore_best_weights=bool(
                early_stopping.get("restore_best_weights", True)
            ),
            min_delta=float(early_stopping.get("min_delta", 0.0)),
        )
    ]


def _best_epoch(history) -> int:
    validation_loss = history.history.get("val_loss")
    if not validation_loss:
        return len(history.history["loss"])
    return int(np.argmin(np.asarray(validation_loss, dtype=float)) + 1)


def _select_final_epochs(
    fold_metrics: pd.DataFrame,
    selected_learning_rate: float,
    training_config: dict,
) -> int:
    strategy = str(training_config.get("final_epoch_strategy", "fixed"))
    if strategy == "fixed":
        return int(training_config["epochs"])
    selected_rows = fold_metrics[
        np.isclose(
            fold_metrics["learning_rate"].astype(float),
            float(selected_learning_rate),
        )
    ]
    if selected_rows.empty:
        return int(training_config["epochs"])
    if strategy == "median_best_epoch":
        return max(1, int(round(float(selected_rows["best_epoch"].median()))))
    if strategy == "mean_best_epoch":
        return max(1, int(round(float(selected_rows["best_epoch"].mean()))))
    raise ValueError(f"Unsupported final_epoch_strategy: {strategy}")


def _model_output_health(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], pd.DataFrame]:
    output_layer = model.get_layer("next_day_adl")
    hidden_model = keras.Model(model.input, output_layer.input)
    hidden_values = np.asarray(
        hidden_model.predict(X, verbose=0),
        dtype=np.float32,
    )
    preactivations = (
        hidden_values @ np.asarray(output_layer.kernel)
        + np.asarray(output_layer.bias)
    )
    return audit_output_preactivations(
        preactivations=preactivations,
        targets=y,
        feature_columns=feature_columns,
        output_bias=np.asarray(output_layer.bias),
    )


def _history_frame(history) -> pd.DataFrame:
    frame = pd.DataFrame(history.history)
    frame.insert(0, "epoch", np.arange(1, len(frame) + 1))
    return frame.rename(
        columns={"loss": "train_mse", "mae": "train_mae"}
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
