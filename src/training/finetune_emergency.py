import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.emergency_dataset import EmergencyWindowDataset
from src.models.attention_rnn_encoder import AttentionRNNEncoder
from src.models.emergency_model import EmergencyRiskModel
from src.utils.io import ensure_dir


def finetune_emergency_model(
    daily_df: pd.DataFrame,
    emergency_events_df: pd.DataFrame,
    config: dict,
    pretrained_encoder_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    feature_columns = [column for column in daily_df.columns if column not in {"user_id", "date"}]
    if not feature_columns:
        raise ValueError("No feature columns found for emergency fine-tuning")

    data_config = config["data"]
    dataset = EmergencyWindowDataset(
        daily_df=daily_df,
        emergency_events_df=emergency_events_df,
        window_size=int(data_config["window_size"]),
        pre_event_days=int(data_config["pre_event_days"]),
        feature_columns=feature_columns,
        exclude_post_event=bool(data_config.get("exclude_post_event", True)),
    )
    if len(dataset) == 0:
        raise ValueError("Emergency dataset has no windows. Add more daily records or reduce window_size.")

    model_config = config["model"]
    encoder = AttentionRNNEncoder(
        input_dim=len(feature_columns),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
    )
    try:
        state_dict = torch.load(pretrained_encoder_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(pretrained_encoder_path, map_location="cpu")
    encoder.load_state_dict(state_dict)

    model = EmergencyRiskModel(
        encoder=encoder,
        head_hidden_dim=int(model_config["emergency_head_hidden_dim"]),
        freeze_encoder=bool(model_config.get("freeze_encoder", True)),
    )
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["training"]["learning_rate"]),
    )
    loss_fn = nn.BCELoss()
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
    )

    final_loss = 0.0
    for _ in range(int(config["training"]["epochs"])):
        model.train()
        model.encoder.eval()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            risk_score, _ = model(X_batch)
            loss = loss_fn(risk_score, y_batch)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

    output_path = ensure_dir(output_dir)
    torch.save(model.emergency_head.state_dict(), output_path / "emergency_head.pt")
    risk_scores = _score_dataset(model, dataset)
    risk_scores.to_csv(output_path / "risk_scores.csv", index=False)

    metrics = _build_metrics(risk_scores, final_loss, model)
    with (output_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def _score_dataset(model: EmergencyRiskModel, dataset: EmergencyWindowDataset) -> pd.DataFrame:
    model.eval()
    with torch.no_grad():
        X = torch.tensor(dataset.X, dtype=torch.float32)
        risk_scores = model(X)[0].cpu().numpy().reshape(-1)

    metadata = dataset.metadata_frame()
    if metadata.empty:
        metadata = pd.DataFrame(
            columns=[
                "user_id",
                "target_date",
                "label",
                "event_date",
                "days_before_event",
            ]
        )
    metadata["risk_score"] = risk_scores
    metadata = metadata.rename(columns={"target_date": "date"})
    columns = [
        "user_id",
        "date",
        "risk_score",
        "label",
        "event_date",
        "days_before_event",
        "window_start_date",
        "window_end_date",
        "event_type",
        "sampling_source",
        "is_post_event_excluded",
    ]
    return metadata[columns]


def _build_metrics(risk_scores: pd.DataFrame, final_loss: float, model: EmergencyRiskModel) -> dict[str, object]:
    labels = risk_scores["label"].astype(int)
    predictions = (risk_scores["risk_score"].astype(float) >= 0.5).astype(int)
    accuracy = float((labels == predictions).mean()) if len(labels) else float("nan")
    encoder_frozen = all(not parameter.requires_grad for parameter in model.encoder.parameters())
    return {
        "loss": final_loss,
        "accuracy_at_0_5": accuracy,
        "num_windows": int(len(risk_scores)),
        "num_positive": int((labels == 1).sum()),
        "num_negative": int((labels == 0).sum()),
        "encoder_frozen": encoder_frozen,
    }
