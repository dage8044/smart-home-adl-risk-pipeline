import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.window_dataset import DailyADLWindowDataset
from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.heads import NextDayPredictionHead
from src.models.personalized_model import PersonalizedADLPredictor
from src.utils.io import ensure_dir
from src.utils.metrics import mae, mse


def finetune_personalized_head(
    daily_df: pd.DataFrame,
    user_id: str,
    config: dict,
    pretrained_encoder_path: str | Path,
    pretrained_prediction_head_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    user_daily = _select_recent_user_days(
        daily_df,
        user_id=user_id,
        personalization_days=int(config["data"]["personalization_days"]),
    )
    feature_columns = [column for column in user_daily.columns if column not in {"user_id", "date"}]
    if not feature_columns:
        raise ValueError("No feature columns found for personalization")

    dataset = DailyADLWindowDataset(
        user_daily,
        window_size=int(config["data"]["window_size"]),
        feature_columns=feature_columns,
    )
    validation_windows = int(config["data"]["validation_windows"])
    min_train_windows = int(config["data"]["min_train_windows"])
    if len(dataset) < min_train_windows + validation_windows:
        raise ValueError(
            "Not enough windows for personalization: "
            f"found {len(dataset)}, need at least {min_train_windows + validation_windows}"
        )

    train_slice = slice(0, len(dataset) - validation_windows)
    eval_slice = slice(len(dataset) - validation_windows, len(dataset))

    model_config = config["model"]
    encoder = _load_encoder(
        input_dim=len(feature_columns),
        model_config=model_config,
        pretrained_encoder_path=pretrained_encoder_path,
    )
    base_head = _load_base_prediction_head(
        encoder_output_dim=encoder.output_dim,
        output_dim=len(feature_columns),
        pretrained_prediction_head_path=pretrained_prediction_head_path,
    )
    personalized_model = PersonalizedADLPredictor(
        encoder=encoder,
        output_dim=len(feature_columns),
        head_hidden_dim=int(model_config["personalized_head_hidden_dim"]),
        freeze_encoder=bool(model_config.get("freeze_encoder", True)),
    )

    _train_head(
        model=personalized_model,
        X_train=dataset.X[train_slice],
        y_train=dataset.y[train_slice],
        training_config=config["training"],
    )

    output_path = ensure_dir(Path(output_dir) / str(user_id))
    torch.save(personalized_model.personalized_head.state_dict(), output_path / "personalized_head.pt")

    predictions, metrics = _evaluate_before_after(
        encoder=personalized_model.encoder,
        base_head=base_head,
        personalized_model=personalized_model,
        dataset=dataset,
        eval_slice=eval_slice,
        feature_columns=feature_columns,
        user_id=user_id,
    )
    metrics["encoder_frozen"] = all(not parameter.requires_grad for parameter in personalized_model.encoder.parameters())
    metrics["num_train_windows"] = int(len(dataset.X[train_slice]))
    metrics["num_eval_windows"] = int(len(dataset.X[eval_slice]))
    metrics["personalization_applied"] = bool(metrics["personalized_mse"] < metrics["base_mse"])

    predictions.to_csv(output_path / "personalized_predictions.csv", index=False)
    with (output_path / "before_after_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def _select_recent_user_days(
    daily_df: pd.DataFrame,
    user_id: str,
    personalization_days: int,
) -> pd.DataFrame:
    user_daily = daily_df[daily_df["user_id"].astype(str) == str(user_id)].copy()
    if user_daily.empty:
        raise ValueError(f"No daily ADL records found for user_id={user_id}")
    user_daily["date"] = pd.to_datetime(user_daily["date"], errors="raise")
    user_daily = user_daily.sort_values("date").tail(personalization_days)
    user_daily["date"] = user_daily["date"].dt.date.astype(str)
    return user_daily.reset_index(drop=True)


def _load_encoder(
    input_dim: int,
    model_config: dict,
    pretrained_encoder_path: str | Path,
) -> AttentionRNNEncoder:
    encoder = AttentionRNNEncoder(
        input_dim=input_dim,
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
    )
    encoder.load_state_dict(_load_state_dict(pretrained_encoder_path))
    return encoder


def _load_base_prediction_head(
    encoder_output_dim: int,
    output_dim: int,
    pretrained_prediction_head_path: str | Path,
) -> NextDayPredictionHead:
    head = NextDayPredictionHead(input_dim=encoder_output_dim, output_dim=output_dim)
    head.load_state_dict(_load_state_dict(pretrained_prediction_head_path))
    head.eval()
    return head


def _load_state_dict(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _train_head(
    model: PersonalizedADLPredictor,
    X_train,
    y_train,
    training_config: dict,
) -> None:
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(
        train_dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(training_config["learning_rate"]),
    )
    loss_fn = nn.MSELoss()

    for _ in range(int(training_config["epochs"])):
        model.train()
        model.encoder.eval()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            prediction, _ = model(X_batch)
            loss = loss_fn(prediction, y_batch)
            loss.backward()
            optimizer.step()


def _evaluate_before_after(
    encoder: AttentionRNNEncoder,
    base_head: NextDayPredictionHead,
    personalized_model: PersonalizedADLPredictor,
    dataset: DailyADLWindowDataset,
    eval_slice: slice,
    feature_columns: list[str],
    user_id: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    X_eval = torch.tensor(dataset.X[eval_slice], dtype=torch.float32)
    y_true = dataset.y[eval_slice]
    metadata = dataset.metadata_frame().iloc[eval_slice].reset_index(drop=True)

    encoder.eval()
    base_head.eval()
    personalized_model.eval()
    with torch.no_grad():
        context_vector, _ = encoder(X_eval)
        base_pred = base_head(context_vector).cpu().numpy()
        personalized_pred = personalized_model(X_eval)[0].cpu().numpy()

    predictions = metadata.rename(columns={"target_date": "date"}).copy()
    predictions["user_id"] = user_id
    base_anomaly_scores = np.mean(np.abs(y_true - base_pred), axis=1)
    personalized_anomaly_scores = np.mean(np.abs(y_true - personalized_pred), axis=1)
    predictions["base_anomaly_score"] = base_anomaly_scores
    predictions["personalized_anomaly_score"] = personalized_anomaly_scores
    for index, feature in enumerate(feature_columns):
        predictions[f"true_{feature}"] = y_true[:, index]
        predictions[f"base_pred_{feature}"] = base_pred[:, index]
        predictions[f"personalized_pred_{feature}"] = personalized_pred[:, index]

    metrics = {
        "base_mse": mse(y_true, base_pred),
        "base_mae": mae(y_true, base_pred),
        "personalized_mse": mse(y_true, personalized_pred),
        "personalized_mae": mae(y_true, personalized_pred),
        "mse_delta": mse(y_true, personalized_pred) - mse(y_true, base_pred),
        "mae_delta": mae(y_true, personalized_pred) - mae(y_true, base_pred),
        "base_mean_anomaly_score": float(np.mean(base_anomaly_scores)),
        "personalized_mean_anomaly_score": float(np.mean(personalized_anomaly_scores)),
        "anomaly_score_delta": float(
            np.mean(personalized_anomaly_scores) - np.mean(base_anomaly_scores)
        ),
    }
    return predictions, metrics
