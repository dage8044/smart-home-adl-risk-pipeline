from pathlib import Path

import pandas as pd


def plot_user_timeline(daily_df: pd.DataFrame, user_id: str, output_path: str | Path) -> None:
    """Plot a user's total tracked ADL percentage over time."""
    _require_matplotlib()
    import matplotlib.pyplot as plt

    user_df = daily_df[daily_df["user_id"].astype(str) == str(user_id)].copy()
    feature_columns = [column for column in daily_df.columns if column not in {"user_id", "date"}]
    user_df["date"] = pd.to_datetime(user_df["date"])
    user_df["total_percentage"] = user_df[feature_columns].sum(axis=1)
    user_df.sort_values("date").plot(x="date", y="total_percentage", kind="line")
    plt.ylabel("Tracked ADL percentage")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization helpers") from exc
