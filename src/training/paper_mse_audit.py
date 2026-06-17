from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.window_dataset import DailyADLWindowDataset
from src.utils.metrics import mae, mse


def evaluate_naive_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window_size: int,
) -> dict[str, dict[str, float]]:
    feature_columns = [
        column
        for column in train_df.columns
        if column not in {"user_id", "date"}
    ]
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
    global_mean = np.broadcast_to(
        train_dataset.y.mean(axis=0),
        test_dataset.y.shape,
    )
    predictions = {
        "global_train_mean": global_mean,
        "previous_day": test_dataset.X[:, -1, :],
        "rolling_window_mean": test_dataset.X.mean(axis=1),
    }
    return {
        name: {
            "mse": mse(test_dataset.y, prediction),
            "mae": mae(test_dataset.y, prediction),
        }
        for name, prediction in predictions.items()
    }


def audit_saved_predictions(
    predictions_df: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    true_columns = [
        column
        for column in predictions_df.columns
        if column.startswith("true_")
    ]
    prediction_columns = [
        f"pred_{column.removeprefix('true_')}"
        for column in true_columns
    ]
    if not true_columns or not set(prediction_columns).issubset(
        predictions_df.columns
    ):
        raise ValueError("Prediction frame does not contain true/pred columns")

    y_true = predictions_df[true_columns].to_numpy(dtype=float)
    y_pred = predictions_df[prediction_columns].to_numpy(dtype=float)
    squared_error = np.square(y_true - y_pred)
    absolute_error = np.abs(y_true - y_pred)
    activity_errors = pd.DataFrame(
        {
            "activity": [
                column.removeprefix("true_")
                for column in true_columns
            ],
            "mse": squared_error.mean(axis=0),
            "mae": absolute_error.mean(axis=0),
            "target_positive_rate": (y_true > 0).mean(axis=0),
        }
    ).sort_values("mse", ascending=False)
    summary = {
        "mse": float(squared_error.mean()),
        "mae": float(absolute_error.mean()),
        "prediction_zero_rate": float((y_pred == 0).mean()),
        "target_zero_rate": float((y_true == 0).mean()),
    }
    return summary, activity_errors.reset_index(drop=True)


def audit_output_preactivations(
    preactivations: np.ndarray,
    targets: np.ndarray,
    feature_columns: list[str],
    output_bias: np.ndarray,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    preactivations = np.asarray(preactivations, dtype=float)
    targets = np.asarray(targets, dtype=float)
    output_bias = np.asarray(output_bias, dtype=float)
    if preactivations.shape != targets.shape:
        raise ValueError("Preactivations and targets must have equal shapes")
    if preactivations.shape[1] != len(feature_columns):
        raise ValueError("Feature count does not match preactivation width")
    if output_bias.shape != (len(feature_columns),):
        raise ValueError("Output bias does not match feature count")

    predictions = np.maximum(preactivations, 0.0)
    always_zero = np.all(preactivations <= 0.0, axis=0)
    target_observed = np.any(targets > 0.0, axis=0)
    dead_relevant_output = always_zero & target_observed
    total_target_mass = float(targets.sum())
    dead_target_mass = float(targets[:, dead_relevant_output].sum())
    dead_target_mass_fraction = (
        dead_target_mass / total_target_mass
        if total_target_mass > 0.0
        else 0.0
    )
    activity_health = pd.DataFrame(
        {
            "activity": feature_columns,
            "target_zero_rate": (targets == 0).mean(axis=0),
            "target_observed": target_observed,
            "preactivation_nonpositive_rate": (
                preactivations <= 0
            ).mean(axis=0),
            "prediction_zero_rate": (predictions == 0).mean(axis=0),
            "always_zero_prediction": always_zero,
            "dead_relevant_output": dead_relevant_output,
            "output_bias": output_bias,
        }
    )
    summary = {
        "preactivation_nonpositive_rate": float(
            (preactivations <= 0).mean()
        ),
        "prediction_zero_rate": float((predictions == 0).mean()),
        "target_zero_rate": float((targets == 0).mean()),
        "always_zero_activity_count": int(always_zero.sum()),
        "dead_relevant_activity_count": int(
            dead_relevant_output.sum()
        ),
        "dead_target_mass_fraction": dead_target_mass_fraction,
        "nonpositive_bias_count": int((output_bias <= 0).sum()),
    }
    return summary, activity_health
