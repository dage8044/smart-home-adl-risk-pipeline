import pandas as pd


def merge_consecutive_activities(events_df: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive rows with the same user_id and activity into activity segments."""
    required = {"user_id", "timestamp", "activity"}
    missing = required.difference(events_df.columns)
    if missing:
        raise ValueError(f"events_df is missing required columns: {sorted(missing)}")

    events = events_df.copy()
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="raise")
    events = events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    previous_user = events["user_id"].shift()
    previous_activity = events["activity"].shift()
    starts_new_segment = (events["user_id"] != previous_user) | (events["activity"] != previous_activity)
    events["_segment_id"] = starts_new_segment.cumsum()

    segments = (
        events.groupby(["_segment_id", "user_id", "activity"], sort=False)
        .agg(start_time=("timestamp", "min"), end_time=("timestamp", "max"))
        .reset_index()
    )
    segments["duration_seconds"] = (
        segments["end_time"] - segments["start_time"]
    ).dt.total_seconds().clip(lower=0)
    return segments[["user_id", "activity", "start_time", "end_time", "duration_seconds"]]
