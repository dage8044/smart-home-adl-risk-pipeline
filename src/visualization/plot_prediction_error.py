from pathlib import Path

import pandas as pd


def plot_prediction_error(error_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot prediction MAE over scored days."""
    _require_matplotlib()
    import matplotlib.pyplot as plt

    error_df = error_df.copy()
    error_df["date"] = pd.to_datetime(error_df["date"])
    error_df.sort_values("date").plot(x="date", y="mae", kind="line")
    plt.ylabel("MAE")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization helpers") from exc

