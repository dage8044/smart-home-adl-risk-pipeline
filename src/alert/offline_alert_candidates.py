import json
from pathlib import Path

import pandas as pd

from src.utils.io import ensure_dir


def build_offline_alert_candidates(
    anomaly_df: pd.DataFrame | None,
    risk_df: pd.DataFrame | None,
    config: dict,
    output_dir: str | Path,
) -> dict[str, object]:
    """Convert offline anomaly/risk scores into alert candidates.

    This does not send alerts. It only writes review candidates.
    """
    alert_config = config["alert"]
    anomaly = _normalize_anomaly_frame(anomaly_df)
    risk = _normalize_risk_frame(risk_df)
    scored = _merge_scores(anomaly, risk)

    risk_threshold = float(alert_config["emergency_risk_threshold"])
    high_risk_threshold = float(
        alert_config.get("high_emergency_risk_threshold", risk_threshold)
    )
    combined_risk_threshold = float(
        alert_config.get("combined_risk_threshold", risk_threshold)
    )
    combined_z_threshold = float(
        alert_config.get("combined_zscore_threshold", 0.0)
    )
    use_anomaly_only = bool(alert_config.get("allow_anomaly_only", True))

    scored["risk_rule_triggered"] = (
        scored["risk_score"].astype(float) >= risk_threshold
    )
    scored["anomaly_rule_triggered"] = (
        scored["is_anomaly"].astype(bool) & use_anomaly_only
    )
    scored["combined_rule_triggered"] = (
        (scored["risk_score"].astype(float) >= combined_risk_threshold)
        & (scored["z_score"].astype(float) >= combined_z_threshold)
    )
    scored["alert_candidate"] = (
        scored["risk_rule_triggered"]
        | scored["anomaly_rule_triggered"]
        | scored["combined_rule_triggered"]
    )
    scored["alert_severity"] = scored.apply(
        lambda row: _severity(row, high_risk_threshold),
        axis=1,
    )
    scored["alert_reason"] = scored.apply(_reason, axis=1)
    scored["dispatch_status"] = "not_dispatched_offline_review_only"

    output_path = ensure_dir(output_dir)
    scored.to_csv(output_path / "offline_alert_scores.csv", index=False)
    candidates = scored[scored["alert_candidate"]].copy()
    candidates.to_csv(output_path / "offline_alert_candidates.csv", index=False)
    summary = {
        "dispatch_enabled": False,
        "num_scored_rows": int(len(scored)),
        "num_alert_candidates": int(len(candidates)),
        "num_risk_rule": int(scored["risk_rule_triggered"].sum()),
        "num_anomaly_rule": int(scored["anomaly_rule_triggered"].sum()),
        "num_combined_rule": int(scored["combined_rule_triggered"].sum()),
        "thresholds": {
            "emergency_risk_threshold": risk_threshold,
            "high_emergency_risk_threshold": high_risk_threshold,
            "combined_risk_threshold": combined_risk_threshold,
            "combined_zscore_threshold": combined_z_threshold,
            "allow_anomaly_only": use_anomaly_only,
        },
    }
    with (output_path / "offline_alert_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)
    return summary


def _normalize_anomaly_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "user_id",
        "date",
        "is_anomaly",
        "z_score",
        "mae",
        "mse",
        "num_deviated_activities",
        "deviated_activities",
    ]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    output = frame.copy()
    for column, default in {
        "is_anomaly": False,
        "z_score": 0.0,
        "mae": 0.0,
        "mse": 0.0,
        "num_deviated_activities": 0,
        "deviated_activities": "",
    }.items():
        if column not in output:
            output[column] = default
    return output[columns]


def _normalize_risk_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "user_id",
        "date",
        "risk_score",
        "label",
        "event_date",
        "days_before_event",
        "event_type",
        "sampling_source",
    ]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    output = frame.copy()
    for column, default in {
        "risk_score": 0.0,
        "label": "",
        "event_date": "",
        "days_before_event": "",
        "event_type": "",
        "sampling_source": "",
    }.items():
        if column not in output:
            output[column] = default
    return output[columns]


def _merge_scores(anomaly: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    scored = pd.merge(
        anomaly,
        risk,
        on=["user_id", "date"],
        how="outer",
    )
    fill_values = {
        "is_anomaly": False,
        "z_score": 0.0,
        "mae": 0.0,
        "mse": 0.0,
        "num_deviated_activities": 0,
        "deviated_activities": "",
        "risk_score": 0.0,
        "label": "",
        "event_date": "",
        "days_before_event": "",
        "event_type": "",
        "sampling_source": "",
    }
    scored = scored.fillna(fill_values)
    if scored.empty:
        return pd.DataFrame(
            columns=list(fill_values.keys()) + ["user_id", "date"]
        )
    scored["date"] = pd.to_datetime(scored["date"], errors="raise").dt.date.astype(str)
    return scored.sort_values(["user_id", "date"]).reset_index(drop=True)


def _severity(row: pd.Series, high_risk_threshold: float) -> str:
    if not bool(row["alert_candidate"]):
        return "none"
    high_risk = float(row["risk_score"]) >= high_risk_threshold
    if high_risk or (
        bool(row["risk_rule_triggered"]) and bool(row["anomaly_rule_triggered"])
    ):
        return "high"
    if bool(row["risk_rule_triggered"]) or bool(row["combined_rule_triggered"]):
        return "medium"
    return "low"


def _reason(row: pd.Series) -> str:
    reasons = []
    if bool(row["risk_rule_triggered"]):
        reasons.append("emergency_risk_threshold")
    if bool(row["anomaly_rule_triggered"]):
        reasons.append("adl_anomaly")
    if bool(row["combined_rule_triggered"]):
        reasons.append("combined_risk_anomaly")
    return ";".join(reasons)
