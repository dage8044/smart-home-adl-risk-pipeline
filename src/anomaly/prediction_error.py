import pandas as pd


def compute_prediction_errors(predictions_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily prediction errors and per-activity absolute errors."""
    required = {"user_id", "date"}
    missing = required.difference(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df is missing required columns: {sorted(missing)}")

    feature_names = _extract_feature_names(predictions_df)
    if not feature_names:
        raise ValueError("predictions_df must contain true_* and pred_* feature columns")

    summary_rows = []
    activity_rows = []
    for row in predictions_df.itertuples(index=False):
        row_dict = row._asdict()
        abs_errors = []
        squared_errors = []
        for feature in feature_names:
            true_value = float(row_dict[f"true_{feature}"])
            pred_value = float(row_dict[f"pred_{feature}"])
            abs_error = abs(true_value - pred_value)
            abs_errors.append(abs_error)
            squared_errors.append((true_value - pred_value) ** 2)
            activity_rows.append(
                {
                    "user_id": row_dict["user_id"],
                    "date": row_dict["date"],
                    "activity": feature,
                    "y_true": true_value,
                    "y_pred": pred_value,
                    "abs_error": abs_error,
                }
            )
        summary_rows.append(
            {
                "user_id": row_dict["user_id"],
                "date": row_dict["date"],
                "mae": sum(abs_errors) / len(abs_errors),
                "mse": sum(squared_errors) / len(squared_errors),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(activity_rows)


def _extract_feature_names(predictions_df: pd.DataFrame) -> list[str]:
    true_features = {
        column.removeprefix("true_")
        for column in predictions_df.columns
        if column.startswith("true_")
    }
    pred_features = {
        column.removeprefix("pred_")
        for column in predictions_df.columns
        if column.startswith("pred_")
    }
    return sorted(true_features.intersection(pred_features))

