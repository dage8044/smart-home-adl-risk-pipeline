from pathlib import Path

import pandas as pd


def plot_anomaly_case(anomaly_report_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot activity values for one anomaly explanation report."""
    _require_matplotlib()
    import matplotlib.pyplot as plt

    if anomaly_report_df.empty:
        return
    anomaly_report_df.plot(x="activity", y="actual_value", kind="bar")
    plt.ylabel("Actual value")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization helpers") from exc

