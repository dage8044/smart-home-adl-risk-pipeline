import pandas as pd


def align_daily_adl_to_reference(
    daily_df: pd.DataFrame,
    reference_columns: list[str],
    fill_missing: float = 0.0,
) -> pd.DataFrame:
    """Align a daily ADL table to a reference feature order."""
    required = {"user_id", "date"}
    missing_required = required.difference(daily_df.columns)
    if missing_required:
        raise ValueError(f"daily_df is missing required columns: {sorted(missing_required)}")

    aligned = daily_df.copy()
    feature_columns = [column for column in reference_columns if column not in {"user_id", "date"}]
    for feature in feature_columns:
        if feature not in aligned.columns:
            aligned[feature] = fill_missing

    output_columns = ["user_id", "date", *feature_columns]
    aligned = aligned[output_columns].copy()
    aligned[feature_columns] = aligned[feature_columns].fillna(fill_missing).astype(float)
    return aligned


def validate_daily_adl_feature_contract(
    daily_df: pd.DataFrame,
    reference_columns: list[str],
    strict_order: bool = True,
) -> dict[str, object]:
    """Validate dimension, order, numeric values, and percentage range."""
    expected = list(reference_columns)
    actual = list(daily_df.columns)
    errors = []

    if strict_order and actual != expected:
        errors.append("column_order_mismatch")
    elif set(actual) != set(expected):
        errors.append("column_set_mismatch")

    feature_columns = [column for column in expected if column not in {"user_id", "date"}]
    missing_features = [column for column in feature_columns if column not in daily_df.columns]
    if missing_features:
        errors.append("missing_features")

    numeric_columns = [column for column in feature_columns if column in daily_df.columns]
    for column in numeric_columns:
        values = pd.to_numeric(daily_df[column], errors="coerce")
        if values.isna().any():
            errors.append(f"non_numeric:{column}")
        if ((values < 0) | (values > 100)).any():
            errors.append(f"out_of_range:{column}")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "expected_num_columns": len(expected),
        "actual_num_columns": len(actual),
        "feature_columns": feature_columns,
    }

