from pathlib import Path
from typing import Any

import pandas as pd

from src.data.casas_loader import infer_sensor_type


CANONICAL_COLUMNS = [
    "user_id",
    "timestamp",
    "sensor_id",
    "sensor_type",
    "location",
    "value",
    "activity",
]

COLUMN_ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date_time", "event_time"],
    "sensor_id": ["sensor_id", "sensor", "sensorid", "device_id"],
    "sensor_type": ["sensor_type", "type", "device_type"],
    "location": ["location", "place", "room", "spot"],
    "value": ["value", "state", "reading", "status"],
    "activity": ["activity", "label", "activity_label", "adl_label"],
    "user_id": ["user_id", "user", "resident", "participant", "subject_id"],
}


def load_ribboncare_events(
    raw_data_dir: str | Path,
    activity_mapping: dict[str, str] | None = None,
    user_id_default: str = "ribboncare_user",
    require_activity_label: bool = True,
) -> pd.DataFrame:
    """Load Ribboncare event files and return the internal event schema."""
    raw_path = Path(raw_data_dir)
    files = sorted(
        path
        for pattern in ("*.csv", "*.tsv", "*.txt")
        for path in raw_path.glob(pattern)
        if path.is_file()
    )
    if not files:
        raise FileNotFoundError(f"No Ribboncare event files found in {raw_path}")

    frames = [
        standardize_ribboncare_columns(
            _read_event_file(path),
            activity_mapping=activity_mapping,
            user_id_default=user_id_default,
            require_activity_label=require_activity_label,
        )
        for path in files
    ]
    events = pd.concat(frames, ignore_index=True)
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="raise")
    return events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)[CANONICAL_COLUMNS]


def standardize_ribboncare_columns(
    df: pd.DataFrame,
    activity_mapping: dict[str, str] | None = None,
    user_id_default: str = "ribboncare_user",
    require_activity_label: bool = True,
) -> pd.DataFrame:
    """Standardize Ribboncare events while requiring activity labels by default."""
    normalized = {_normalize_name(column): column for column in df.columns}
    output = pd.DataFrame()

    for target, aliases in COLUMN_ALIASES.items():
        source = _find_source_column(normalized, aliases)
        if source is not None:
            output[target] = df[source]

    if "timestamp" not in output:
        output["timestamp"] = _build_timestamp_from_date_time(df)

    if "user_id" not in output:
        output["user_id"] = user_id_default

    if require_activity_label and "activity" not in output:
        raise ValueError("Ribboncare Priority 3 adapter requires an activity label column")

    required = ["timestamp", "sensor_id", "location", "value"]
    if require_activity_label:
        required.append("activity")
    missing = [column for column in required if column not in output]
    if missing:
        raise ValueError(f"Missing required Ribboncare columns after standardization: {missing}")

    if "sensor_type" not in output:
        output["sensor_type"] = output["sensor_id"].map(infer_sensor_type)

    if "activity" not in output:
        output["activity"] = "Unknown_Activity"

    mapping = activity_mapping or {}
    output["activity"] = output["activity"].astype(str).map(lambda value: mapping.get(value, value))
    output["timestamp"] = pd.to_datetime(output["timestamp"], errors="raise")
    return output[CANONICAL_COLUMNS]


def load_activity_mapping(mapping_yaml: dict[str, Any] | None) -> dict[str, str]:
    """Extract source-to-common activity mapping from a YAML dictionary."""
    if not mapping_yaml:
        return {}
    mapping = mapping_yaml.get("mapping", {})
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValueError("activity mapping must be a dictionary")
    return {str(source): str(target) for source, target in mapping.items()}


def _read_event_file(path: Path) -> pd.DataFrame:
    separator = "\t" if path.suffix.lower() == ".tsv" else None
    try:
        return pd.read_csv(path, sep=separator, engine="python")
    except pd.errors.ParserError:
        return pd.read_csv(path, sep=r"\s+", engine="python")


def _find_source_column(normalized_columns: dict[str, str], aliases: list[str]) -> str | None:
    for alias in aliases:
        source = normalized_columns.get(_normalize_name(alias))
        if source is not None:
            return source
    return None


def _normalize_name(name: object) -> str:
    return str(name).lstrip("\ufeff").strip().lower().replace(" ", "_")


def _build_timestamp_from_date_time(df: pd.DataFrame) -> pd.Series:
    normalized = {_normalize_name(column): column for column in df.columns}
    date_col = normalized.get("date")
    time_col = normalized.get("time")
    if date_col is None or time_col is None:
        raise ValueError("Ribboncare input requires timestamp or date/time columns")
    return df[date_col].astype(str) + " " + df[time_col].astype(str)

