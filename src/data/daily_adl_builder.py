from datetime import timedelta

import pandas as pd


SECONDS_PER_DAY = 24 * 60 * 60


def build_daily_adl_table(
    segments_df: pd.DataFrame,
    exclude_activities: list[str] | None = None,
) -> pd.DataFrame:
    """Build user-day activity percentage table from activity segments."""
    required = {"user_id", "activity", "start_time", "end_time"}
    missing = required.difference(segments_df.columns)
    if missing:
        raise ValueError(f"segments_df is missing required columns: {sorted(missing)}")

    excluded = set(exclude_activities or [])
    rows = []
    for segment in segments_df.itertuples(index=False):
        activity = str(segment.activity)
        if activity in excluded:
            continue
        start = pd.Timestamp(segment.start_time)
        end = pd.Timestamp(segment.end_time)
        if end < start:
            raise ValueError("segment end_time must be greater than or equal to start_time")
        rows.extend(_split_segment_by_day(segment.user_id, activity, start, end))

    if not rows:
        return pd.DataFrame(columns=["user_id", "date"])

    durations = pd.DataFrame(rows)
    grouped = (
        durations.groupby(["user_id", "date", "activity"], as_index=False)["duration_seconds"]
        .sum()
    )
    grouped["percentage"] = grouped["duration_seconds"] / SECONDS_PER_DAY * 100.0
    daily = grouped.pivot_table(
        index=["user_id", "date"],
        columns="activity",
        values="percentage",
        fill_value=0.0,
        aggfunc="sum",
    ).reset_index()
    daily.columns.name = None

    activity_columns = sorted(column for column in daily.columns if column not in {"user_id", "date"})
    return daily[["user_id", "date", *activity_columns]].sort_values(["user_id", "date"]).reset_index(drop=True)


def _split_segment_by_day(user_id: str, activity: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    if end == start:
        return [
            {
                "user_id": user_id,
                "date": start.date().isoformat(),
                "activity": activity,
                "duration_seconds": 0.0,
            }
        ]

    rows = []
    cursor = start
    while cursor < end:
        next_midnight = pd.Timestamp(cursor.date()) + timedelta(days=1)
        chunk_end = min(end, next_midnight)
        rows.append(
            {
                "user_id": user_id,
                "date": cursor.date().isoformat(),
                "activity": activity,
                "duration_seconds": (chunk_end - cursor).total_seconds(),
            }
        )
        cursor = chunk_end
    return rows

