from pathlib import Path

import pandas as pd


def plot_daily_pattern(daily_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot mean daily activity percentages."""
    _require_matplotlib()
    import matplotlib.pyplot as plt

    feature_columns = [column for column in daily_df.columns if column not in {"user_id", "date"}]
    daily_df[feature_columns].mean().plot(kind="bar")
    plt.ylabel("Daily percentage")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization helpers") from exc

