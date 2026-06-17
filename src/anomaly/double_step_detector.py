import pandas as pd

from src.anomaly.boxplot_explainer import (
    explain_activity_deviations,
    fit_activity_boxplot_bounds,
)
from src.anomaly.prediction_error import compute_prediction_errors
from src.anomaly.zscore_detector import (
    compute_error_zscores,
    detect_zscore_anomalies,
    fit_error_zscore_stats,
    zscore_threshold_from_p_value,
)


def run_double_step_detection(
    train_predictions_df: pd.DataFrame,
    test_predictions_df: pd.DataFrame,
    reference_daily_df: pd.DataFrame,
    scored_daily_df: pd.DataFrame,
    p_value: float = 0.925,
    iqr_multiplier: float = 1.5,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Run z-score plus activity-deviation anomaly detection."""
    train_errors, _ = compute_prediction_errors(train_predictions_df)
    test_errors, activity_errors = compute_prediction_errors(test_predictions_df)

    stats = fit_error_zscore_stats(train_errors, error_column="mae")
    z_threshold = zscore_threshold_from_p_value(p_value)
    scored_errors = compute_error_zscores(test_errors, stats, error_column="mae")
    zscore_candidates = detect_zscore_anomalies(scored_errors, z_threshold)

    bounds = fit_activity_boxplot_bounds(reference_daily_df, iqr_multiplier=iqr_multiplier)
    deviations = explain_activity_deviations(scored_daily_df, bounds)

    anomalies = _combine_double_step(zscore_candidates, deviations)
    stats_with_threshold = {**stats, "z_threshold": z_threshold, "p_value": p_value}
    return {
        "train_errors": train_errors,
        "test_errors": scored_errors,
        "activity_errors": activity_errors,
        "bounds": bounds,
        "deviations": deviations,
        "anomalies": anomalies,
        "stats": stats_with_threshold,
    }


def _combine_double_step(zscore_df: pd.DataFrame, deviations_df: pd.DataFrame) -> pd.DataFrame:
    if deviations_df.empty:
        combined = zscore_df.copy()
        combined["num_deviated_activities"] = 0
        combined["deviated_activities"] = ""
        combined["is_anomaly"] = False
        return combined

    deviation_summary = (
        deviations_df.groupby(["user_id", "date"], as_index=False)
        .agg(
            num_deviated_activities=("activity", "count"),
            deviated_activities=("activity", lambda values: ",".join(sorted(map(str, values)))),
        )
    )
    combined = zscore_df.merge(deviation_summary, on=["user_id", "date"], how="left")
    combined["num_deviated_activities"] = combined["num_deviated_activities"].fillna(0).astype(int)
    combined["deviated_activities"] = combined["deviated_activities"].fillna("")
    combined["is_anomaly"] = combined["is_zscore_anomaly"] & (combined["num_deviated_activities"] > 0)
    columns = [
        "user_id",
        "date",
        "mae",
        "mse",
        "z_score",
        "is_zscore_anomaly",
        "is_anomaly",
        "num_deviated_activities",
        "deviated_activities",
    ]
    return combined[columns]

