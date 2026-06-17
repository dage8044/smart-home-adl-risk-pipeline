from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EmergencyWindowMetadata:
    user_id: str
    window_start_date: str
    window_end_date: str
    target_date: str
    label: int
    event_date: str
    days_before_event: object
    event_type: str
    sampling_source: str
    is_post_event_excluded: bool


class EmergencyWindowDataset(Dataset):
    """Binary emergency pre-event window dataset."""

    def __init__(
        self,
        daily_df: pd.DataFrame,
        emergency_events_df: pd.DataFrame,
        window_size: int = 15,
        pre_event_days: int = 30,
        feature_columns: list[str] | None = None,
        exclude_post_event: bool = True,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")

        required_daily = {"user_id", "date"}
        missing_daily = required_daily.difference(daily_df.columns)
        if missing_daily:
            raise ValueError(f"daily_df is missing required columns: {sorted(missing_daily)}")

        self.window_size = window_size
        self.pre_event_days = pre_event_days
        self.feature_columns = feature_columns or [
            column for column in daily_df.columns if column not in {"user_id", "date"}
        ]
        self.exclude_post_event = exclude_post_event
        self.events = _normalize_emergency_events(emergency_events_df, pre_event_days)
        self.X, self.y, self.metadata = self._build_windows(daily_df)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return (
            torch.tensor(self.X[index], dtype=torch.float32),
            torch.tensor([self.y[index]], dtype=torch.float32),
        )

    def metadata_frame(self) -> pd.DataFrame:
        return pd.DataFrame([item.__dict__ for item in self.metadata])

    def _build_windows(self, daily_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[EmergencyWindowMetadata]]:
        daily = daily_df.copy()
        daily["date"] = pd.to_datetime(daily["date"], errors="raise")
        daily[self.feature_columns] = daily[self.feature_columns].fillna(0.0).astype(float)

        inputs = []
        labels = []
        metadata = []
        for user_id, user_df in daily.sort_values(["user_id", "date"]).groupby("user_id", sort=False):
            values = user_df[self.feature_columns].to_numpy(dtype=np.float32)
            dates = user_df["date"].tolist()
            user_events = self.events[self.events["user_id"].astype(str) == str(user_id)].copy()

            for start in range(0, len(user_df) - self.window_size + 1):
                end = start + self.window_size
                target_date = dates[end - 1]
                label_info = _label_target_date(
                    target_date=target_date,
                    user_events=user_events,
                    pre_event_days=self.pre_event_days,
                    exclude_post_event=self.exclude_post_event,
                )
                if label_info["skip"]:
                    continue

                inputs.append(values[start : end - 1])
                labels.append(label_info["label"])
                metadata.append(
                    EmergencyWindowMetadata(
                        user_id=str(user_id),
                        window_start_date=dates[start].date().isoformat(),
                        window_end_date=dates[end - 2].date().isoformat(),
                        target_date=target_date.date().isoformat(),
                        label=int(label_info["label"]),
                        event_date=label_info["event_date"],
                        days_before_event=label_info["days_before_event"],
                        event_type=label_info["event_type"],
                        sampling_source=label_info["sampling_source"],
                        is_post_event_excluded=bool(label_info["post_event_excluded"]),
                    )
                )

        input_shape = (0, self.window_size - 1, len(self.feature_columns))
        X = np.stack(inputs).astype(np.float32) if inputs else np.empty(input_shape, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float32) if labels else np.empty((0,), dtype=np.float32)
        return X, y, metadata


def _normalize_emergency_events(events_df: pd.DataFrame, pre_event_days: int) -> pd.DataFrame:
    columns = ["user_id", "event_date", "event_type", "data_start_date", "data_end_date"]
    if events_df.empty:
        return pd.DataFrame(columns=columns)

    required = {"user_id", "event_date"}
    missing = required.difference(events_df.columns)
    if missing:
        raise ValueError(f"emergency_events_df is missing required columns: {sorted(missing)}")

    events = events_df.copy()
    events["event_date"] = pd.to_datetime(events["event_date"], errors="raise")
    if "data_start_date" not in events:
        events["data_start_date"] = events["event_date"] - pd.to_timedelta(pre_event_days, unit="D")
    if "data_end_date" not in events:
        events["data_end_date"] = events["event_date"] - pd.to_timedelta(1, unit="D")
    if "event_type" not in events:
        events["event_type"] = "unknown"

    events["data_start_date"] = pd.to_datetime(events["data_start_date"], errors="raise")
    events["data_end_date"] = pd.to_datetime(events["data_end_date"], errors="raise")
    events["event_type"] = events["event_type"].fillna("unknown").astype(str)
    return events[columns].sort_values(["user_id", "event_date"]).reset_index(drop=True)


def _label_target_date(
    target_date: pd.Timestamp,
    user_events: pd.DataFrame,
    pre_event_days: int,
    exclude_post_event: bool,
) -> dict[str, object]:
    if user_events.empty:
        return _normal_label()

    for event in user_events.itertuples(index=False):
        event_date = pd.Timestamp(event.event_date)
        days_before = int((event_date - target_date).days)
        in_metadata_range = pd.Timestamp(event.data_start_date) <= target_date <= pd.Timestamp(event.data_end_date)
        in_pre_event_window = 1 <= days_before <= pre_event_days
        if in_metadata_range and in_pre_event_window:
            return {
                "label": 1,
                "event_date": event_date.date().isoformat(),
                "days_before_event": days_before,
                "event_type": str(event.event_type),
                "sampling_source": "emergency_pre_event",
                "skip": False,
                "post_event_excluded": False,
            }

    if exclude_post_event and (target_date >= user_events["event_date"]).any():
        return {
            **_normal_label(),
            "skip": True,
            "post_event_excluded": True,
        }
    return _normal_label()


def _normal_label() -> dict[str, object]:
    return {
        "label": 0,
        "event_date": "",
        "days_before_event": "",
        "event_type": "",
        "sampling_source": "normal",
        "skip": False,
        "post_event_excluded": False,
    }

