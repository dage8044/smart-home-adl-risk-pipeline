import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.window_dataset import DailyADLWindowDataset
from src.models.base_predictor import BaseADLPredictor
from src.utils.io import ensure_dir
from src.utils.metrics import mae, mse


def train_base_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
    output_dir: str | Path,
) -> dict[str, float]:
    feature_columns = [column for column in train_df.columns if column not in {"user_id", "date"}]
    if not feature_columns:
        raise ValueError("No feature columns found for base model training")

    window_size = int(config["data"]["window_size"])
    train_dataset = DailyADLWindowDataset(train_df, window_size=window_size, feature_columns=feature_columns)
    test_dataset = DailyADLWindowDataset(test_df, window_size=window_size, feature_columns=feature_columns)
    if len(train_dataset) == 0:
        raise ValueError("Training dataset has no windows. Add more days or reduce window_size.")

    model_config = config["model"]
    model = BaseADLPredictor(
        input_dim=len(feature_columns),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
    )

    training_config = config["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training_config["learning_rate"]))
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        train_dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
    )

    model.train()
    for _ in range(int(training_config["epochs"])):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            prediction, _ = model(X_batch)
            loss = loss_fn(prediction, y_batch)
            loss.backward()
            optimizer.step()

    output_path = ensure_dir(output_dir)
    torch.save(model.encoder.state_dict(), output_path / "encoder.pt")
    torch.save(model.prediction_head.state_dict(), output_path / "prediction_head.pt")

    train_metrics = _evaluate_and_save_predictions(
        model,
        train_dataset,
        feature_columns,
        output_path,
        filename="train_predictions.csv",
        metric_prefix="train",
    )
    test_metrics = _evaluate_and_save_predictions(
        model,
        test_dataset,
        feature_columns,
        output_path,
        filename="predictions.csv",
        metric_prefix="test",
    )
    metrics = {**train_metrics, **test_metrics}
    with (output_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def _evaluate_and_save_predictions(
    model: BaseADLPredictor,
    dataset: DailyADLWindowDataset,
    feature_columns: list[str],
    output_dir: Path,
    filename: str,
    metric_prefix: str,
) -> dict[str, float]:
    if len(dataset) == 0:
        empty = pd.DataFrame(columns=["user_id", "date"])
        empty.to_csv(output_dir / filename, index=False)
        return {
            f"{metric_prefix}_mse": float("nan"),
            f"{metric_prefix}_mae": float("nan"),
            f"num_{metric_prefix}_windows": 0,
        }

    model.eval()
    with torch.no_grad():
        X = torch.tensor(dataset.X, dtype=torch.float32)
        y_true = dataset.y
        y_pred = model(X)[0].cpu().numpy()

    metadata = dataset.metadata_frame().rename(columns={"target_date": "date"})
    prediction_df = metadata.copy()
    for index, feature in enumerate(feature_columns):
        prediction_df[f"true_{feature}"] = y_true[:, index]
        prediction_df[f"pred_{feature}"] = y_pred[:, index]
    prediction_df.to_csv(output_dir / filename, index=False)

    return {
        f"{metric_prefix}_mse": mse(y_true, y_pred),
        f"{metric_prefix}_mae": mae(y_true, y_pred),
        f"num_{metric_prefix}_windows": len(dataset),
    }
