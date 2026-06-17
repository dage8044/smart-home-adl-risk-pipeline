import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.paper_mse_audit import (
    audit_output_preactivations,
    audit_saved_predictions,
    evaluate_naive_baselines,
)
from src.data.window_dataset import DailyADLWindowDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        default="data/processed/casas_paper",
    )
    parser.add_argument(
        "--predictions",
        default=(
            "outputs/casas_paper_attention_rnn_tensorflow/"
            "predictions.csv"
        ),
    )
    parser.add_argument("--window-size", type=int, default=15)
    parser.add_argument(
        "--output",
        default="outputs/paper_mse_gap_audit.json",
    )
    parser.add_argument(
        "--model",
        default="artifacts/attention_rnn_casas_paper_keras/model.keras",
    )
    args = parser.parse_args()

    processed_dir = PROJECT_ROOT / args.processed_dir
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    predictions_df = pd.read_csv(PROJECT_ROOT / args.predictions)

    baselines = evaluate_naive_baselines(
        train_df=train_df,
        test_df=test_df,
        window_size=args.window_size,
    )
    model_summary, activity_errors = audit_saved_predictions(
        predictions_df
    )
    feature_columns = [
        column
        for column in test_df.columns
        if column not in {"user_id", "date"}
    ]
    test_dataset = DailyADLWindowDataset(
        test_df,
        window_size=args.window_size,
        feature_columns=feature_columns,
    )
    model = keras.models.load_model(PROJECT_ROOT / args.model)
    output_layer = model.get_layer("next_day_adl")
    hidden_model = keras.Model(model.input, output_layer.input)
    hidden_values = np.asarray(
        hidden_model.predict(test_dataset.X, verbose=0)
    )
    preactivations = (
        hidden_values @ np.asarray(output_layer.kernel)
        + np.asarray(output_layer.bias)
    )
    output_health, activity_health = audit_output_preactivations(
        preactivations=preactivations,
        targets=test_dataset.y,
        feature_columns=feature_columns,
        output_bias=np.asarray(output_layer.bias),
    )
    report = {
        "paper_reported": {
            "mean_baseline_mse": 8.28,
            "attention_rnn_mse": 4.38,
            "attention_rnn_mae": 0.78,
        },
        "current_data_baselines": baselines,
        "saved_model": model_summary,
        "output_layer_health": output_health,
        "always_zero_activities": activity_health.loc[
            activity_health["always_zero_prediction"],
            "activity",
        ].tolist(),
        "top_activity_errors": activity_errors.head(10).to_dict(
            orient="records"
        ),
    }

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
