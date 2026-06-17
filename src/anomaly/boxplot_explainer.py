import pandas as pd


def fit_activity_boxplot_bounds(
    daily_df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Fit boxplot whisker bounds for each activity feature."""
    feature_columns = [column for column in daily_df.columns if column not in {"user_id", "date"}]
    rows = []
    for feature in feature_columns:
        values = daily_df[feature].astype(float)
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        rows.append(
            {
                "activity": feature,
                "lower_bound": q1 - iqr_multiplier * iqr,
                "upper_bound": q3 + iqr_multiplier * iqr,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
            }
        )
    return pd.DataFrame(rows)


def explain_activity_deviations(
    daily_df: pd.DataFrame,
    bounds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Find day-level activities outside train-derived boxplot bounds."""
    bounds = bounds_df.set_index("activity").to_dict("index")
    rows = []
    for record in daily_df.itertuples(index=False):
        row = record._asdict()
        for activity, bound in bounds.items():
            if activity not in row:
                continue
            actual_value = float(row[activity])
            lower = float(bound["lower_bound"])
            upper = float(bound["upper_bound"])
            if actual_value < lower:
                deviation_type = "lower"
            elif actual_value > upper:
                deviation_type = "upper"
            else:
                continue
            rows.append(
                {
                    "user_id": row["user_id"],
                    "date": row["date"],
                    "activity": activity,
                    "actual_value": actual_value,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "deviation_type": deviation_type,
                }
            )
    return pd.DataFrame(rows)

