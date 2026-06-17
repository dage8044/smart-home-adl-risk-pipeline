from statistics import NormalDist

import pandas as pd


def zscore_threshold_from_p_value(p_value: float) -> float:
    """Convert a one-sided p-value to a standard-normal z threshold."""
    if not 0 < p_value < 1:
        raise ValueError("p_value must be between 0 and 1")
    return NormalDist().inv_cdf(p_value)


def fit_error_zscore_stats(error_df: pd.DataFrame, error_column: str = "mae") -> dict[str, float]:
    """Fit z-score statistics from reference prediction errors."""
    if error_column not in error_df.columns:
        raise ValueError(f"error_df is missing {error_column}")
    mean = float(error_df[error_column].mean())
    std = float(error_df[error_column].std(ddof=0))
    if std == 0:
        std = 1e-12
    return {"mean": mean, "std": std}


def compute_error_zscores(
    error_df: pd.DataFrame,
    stats: dict[str, float],
    error_column: str = "mae",
) -> pd.DataFrame:
    """Compute z-score for prediction errors."""
    scored = error_df.copy()
    scored["z_score"] = (scored[error_column] - stats["mean"]) / stats["std"]
    return scored


def detect_zscore_anomalies(error_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Detect anomaly candidates based on z-score threshold."""
    detected = error_df.copy()
    if "z_score" not in detected.columns:
        raise ValueError("error_df must contain z_score")
    detected["is_zscore_anomaly"] = detected["z_score"] > threshold
    return detected

