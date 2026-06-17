import pandas as pd


def split_by_user_time(daily_df: pd.DataFrame, train_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split each user's daily records into train and test sets."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    required = {"user_id", "date"}
    missing = required.difference(daily_df.columns)
    if missing:
        raise ValueError(f"daily_df is missing required columns: {sorted(missing)}")

    daily = daily_df.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="raise")
    train_frames = []
    test_frames = []

    for _, user_df in daily.sort_values(["user_id", "date"]).groupby("user_id", sort=False):
        split_index = int(len(user_df) * train_ratio)
        if len(user_df) > 1:
            split_index = min(max(split_index, 1), len(user_df) - 1)
        train_frames.append(user_df.iloc[:split_index])
        test_frames.append(user_df.iloc[split_index:])

    train_df = _format_dates(pd.concat(train_frames, ignore_index=True)) if train_frames else daily.iloc[:0].copy()
    test_df = _format_dates(pd.concat(test_frames, ignore_index=True)) if test_frames else daily.iloc[:0].copy()
    return train_df, test_df


def _format_dates(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["date"] = output["date"].dt.date.astype(str)
    return output.reset_index(drop=True)

