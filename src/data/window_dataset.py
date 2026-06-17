from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WindowMetadata:
    user_id: str
    target_date: str


class DailyADLWindowDataset(Dataset):
    """Dataset for next-day ADL prediction using sliding windows."""

    def __init__(
        self,
        daily_df: pd.DataFrame,
        window_size: int = 15,
        feature_columns: list[str] | None = None,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")

        required = {"user_id", "date"}
        missing = required.difference(daily_df.columns)
        if missing:
            raise ValueError(f"daily_df is missing required columns: {sorted(missing)}")

        self.window_size = window_size
        self.feature_columns = feature_columns or [
            column for column in daily_df.columns if column not in {"user_id", "date"}
        ]
        self.X, self.y, self.metadata = self._build_windows(daily_df)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return (
            torch.tensor(self.X[index], dtype=torch.float32),
            torch.tensor(self.y[index], dtype=torch.float32),
        )

    def _build_windows(self, daily_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[WindowMetadata]]:
        daily = daily_df.copy()
        daily["date"] = pd.to_datetime(daily["date"], errors="raise")
        daily[self.feature_columns] = daily[self.feature_columns].fillna(0.0).astype(float)

        inputs = []
        labels = []
        metadata = []
        for user_id, user_df in daily.sort_values(["user_id", "date"]).groupby("user_id", sort=False):
            values = user_df[self.feature_columns].to_numpy(dtype=np.float32)
            dates = user_df["date"].dt.date.astype(str).tolist()
            for start in range(0, len(user_df) - self.window_size + 1):
                end = start + self.window_size
                inputs.append(values[start : end - 1])
                labels.append(values[end - 1])
                metadata.append(WindowMetadata(user_id=str(user_id), target_date=dates[end - 1]))

        input_shape = (0, self.window_size - 1, len(self.feature_columns))
        label_shape = (0, len(self.feature_columns))
        X = np.stack(inputs).astype(np.float32) if inputs else np.empty(input_shape, dtype=np.float32)
        y = np.stack(labels).astype(np.float32) if labels else np.empty(label_shape, dtype=np.float32)
        return X, y, metadata

    def metadata_frame(self) -> pd.DataFrame:
        return pd.DataFrame([item.__dict__ for item in self.metadata])

