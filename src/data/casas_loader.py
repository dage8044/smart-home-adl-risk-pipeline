from pathlib import Path

import pandas as pd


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
    "timestamp": ["timestamp", "time", "datetime", "date_time"],
    "sensor_id": ["sensor_id", "sensor", "sensorid", "sensor_name"],
    "sensor_type": ["sensor_type", "type"],
    "location": ["location", "place", "room", "spot"],
    "value": ["value", "state", "reading", "status"],
    "activity": ["activity", "label", "activity_label"],
    "user_id": ["user_id", "user", "resident", "participant", "home_id"],
}


def load_casas_events(raw_data_dir: str | Path, user_id_default: str = "casas_user") -> pd.DataFrame:
    """Load CASAS raw event files and return the internal event schema."""
    raw_path = Path(raw_data_dir)
    files = sorted(
        path
        for pattern in ("*.csv", "*.tsv", "*.txt")
        for path in raw_path.glob(pattern)
        if path.is_file()
    )
    if not files:
        raise FileNotFoundError(f"No CASAS event files found in {raw_path}")

    frames = [_load_event_file(path, user_id_default=user_id_default) for path in files]
    events = pd.concat(frames, ignore_index=True)
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="raise")
    events = events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return events[CANONICAL_COLUMNS]


def standardize_casas_columns(df: pd.DataFrame, user_id_default: str = "casas_user") -> pd.DataFrame:
    """Standardize a CASAS-like dataframe to the internal event schema."""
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

    required = ["timestamp", "sensor_id", "location", "value", "activity"]
    missing = [column for column in required if column not in output]
    if missing:
        raise ValueError(f"Missing required CASAS columns after standardization: {missing}")

    if "sensor_type" not in output:
        output["sensor_type"] = output["sensor_id"].map(infer_sensor_type)

    output["timestamp"] = pd.to_datetime(output["timestamp"], errors="raise")
    output["activity"] = output["activity"].astype(str)
    return output[CANONICAL_COLUMNS]


def infer_sensor_type(sensor_id: object) -> str:
    value = str(sensor_id).strip().upper()
    if not value:
        return "unknown"
    prefix = value[0]
    mapping = {
        "M": "motion",
        "D": "door",
        "T": "temperature",
        "L": "light",
    }
    return mapping.get(prefix, "unknown")


def _load_event_file(path: Path, user_id_default: str) -> pd.DataFrame:
    separator = "\t" if path.suffix.lower() == ".tsv" else None
    try:
        df = pd.read_csv(path, sep=separator, engine="python")
    except pd.errors.ParserError:
        df = pd.read_csv(path, sep=r"\s+", engine="python")
    return standardize_casas_columns(df, user_id_default=user_id_default)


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
        raise ValueError("CASAS input requires timestamp or date/time columns")
    return df[date_col].astype(str) + " " + df[time_col].astype(str)
