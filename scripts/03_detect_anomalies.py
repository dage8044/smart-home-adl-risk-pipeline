import argparse
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly.double_step_detector import run_double_step_detection
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anomaly.yaml")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    paths = config["paths"]
    anomaly_config = config["anomaly"]

    train_predictions = pd.read_csv(PROJECT_ROOT / paths["train_prediction_path"])
    test_predictions = pd.read_csv(PROJECT_ROOT / paths["test_prediction_path"])
    reference_daily = pd.read_csv(PROJECT_ROOT / paths["reference_daily_adl_path"])
    scored_daily = _extract_scored_daily_from_predictions(test_predictions)

    result = run_double_step_detection(
        train_predictions_df=train_predictions,
        test_predictions_df=test_predictions,
        reference_daily_df=reference_daily,
        scored_daily_df=scored_daily,
        p_value=float(anomaly_config["p_value"]),
        iqr_multiplier=float(anomaly_config["iqr_multiplier"]),
    )

    output_dir = ensure_dir(PROJECT_ROOT / paths["output_dir"])
    result["anomalies"].to_csv(output_dir / "anomalies.csv", index=False)
    result["deviations"].to_csv(output_dir / "anomaly_report.csv", index=False)
    result["train_errors"].to_csv(output_dir / "train_prediction_errors.csv", index=False)
    result["test_errors"].to_csv(output_dir / "test_prediction_errors.csv", index=False)
    result["activity_errors"].to_csv(output_dir / "activity_prediction_errors.csv", index=False)
    result["bounds"].to_csv(output_dir / "activity_boxplot_bounds.csv", index=False)
    with (output_dir / "zscore_stats.json").open("w", encoding="utf-8") as file:
        json.dump(result["stats"], file, indent=2)

    print(f"Saved anomaly outputs to {output_dir}")


def _extract_scored_daily_from_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    rows = predictions_df[["user_id", "date"]].copy()
    for column in predictions_df.columns:
        if column.startswith("true_"):
            rows[column.removeprefix("true_")] = predictions_df[column]
    return rows


if __name__ == "__main__":
    main()

