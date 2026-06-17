import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Iterator

import pandas as pd


SECONDS_PER_DAY = 24 * 60 * 60
ACTIVITY_MARKER = re.compile(r'^(.+?)="(begin|end)"$')
RESIDENT_PREFIX = re.compile(r"^r\d+\.")


@dataclass(frozen=True)
class ActivitySegment:
    user_id: str
    activity: str
    start_time: datetime
    end_time: datetime

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.end_time - self.start_time).total_seconds())


def preprocess_casas_labeled_directory(
    labeled_data_dir: str | Path,
    user_numbers: range,
    user_file_pattern: str = "hh{user_number}.csv",
    output_user_prefix: str = "csh",
    exclude_activities: list[str] | None = None,
    normalize_resident_prefix: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Reproduce the paper's event-to-daily-ADL preprocessing."""
    source_dir = Path(labeled_data_dir)
    excluded = set(exclude_activities or [])
    daily_seconds: dict[tuple[str, str, str], float] = defaultdict(float)
    segment_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    file_reports: list[dict[str, object]] = []

    for user_number in user_numbers:
        source_path = source_dir / user_file_pattern.format(user_number=user_number)
        if not source_path.exists():
            raise FileNotFoundError(f"Missing expected CASAS labeled file: {source_path}")

        user_id = f"{output_user_prefix}{user_number}"
        stats = _empty_file_stats(source_path, user_id)
        segment_count = 0
        for segment in iter_casas_activity_segments(
            source_path,
            user_id=user_id,
            normalize_resident_prefix=normalize_resident_prefix,
            stats=stats,
        ):
            segment_count += 1
            segment_rows.append(
                {
                    "user_id": segment.user_id,
                    "activity": segment.activity,
                    "start_time": segment.start_time,
                    "end_time": segment.end_time,
                    "duration_seconds": segment.duration_seconds,
                }
            )
            if segment.activity in excluded:
                continue
            _add_segment_to_daily_seconds(segment, daily_seconds)

        stats["segment_count"] = segment_count
        file_reports.append(stats)
        manifest_rows.append(
            {
                "user_id": user_id,
                "source_file": source_path.name,
                "size_bytes": source_path.stat().st_size,
                "sha256": sha256_file(source_path),
            }
        )

    daily = _daily_seconds_to_frame(daily_seconds)
    segments = pd.DataFrame(segment_rows)
    manifest = pd.DataFrame(manifest_rows)
    report = _build_report(daily, file_reports, excluded)
    return daily, segments, manifest, report


def iter_casas_activity_segments(
    path: str | Path,
    user_id: str,
    normalize_resident_prefix: bool = True,
    stats: dict[str, object] | None = None,
) -> Iterator[ActivitySegment]:
    """Stream a CASAS labeled file and merge consecutive activity labels."""
    source_path = Path(path)
    counters = stats if stats is not None else _empty_file_stats(source_path, user_id)
    active_activity: str | None = None
    current_activity: str | None = None
    segment_start: datetime | None = None
    segment_end: datetime | None = None

    with source_path.open("r", encoding="utf-8", errors="replace", newline="") as file:
        for row in csv.reader(file):
            if not row:
                counters["blank_rows"] += 1
                continue
            if len(row) < 4:
                counters["invalid_rows"] += 1
                continue

            try:
                timestamp = datetime.fromisoformat(
                    f"{row[0].strip()} {row[1].strip()}"
                )
            except ValueError:
                counters["invalid_rows"] += 1
                continue

            counters["parsed_rows"] += 1
            raw_activity = row[4].strip() if len(row) >= 5 else ""
            marker = ACTIVITY_MARKER.match(raw_activity)

            if marker:
                activity = _normalize_activity(
                    marker.group(1),
                    normalize_resident_prefix=normalize_resident_prefix,
                )
                marker_type = marker.group(2)
                counters["marker_rows"] += 1
                if marker_type == "begin":
                    if active_activity is not None:
                        counters["begin_while_active"] += 1
                    active_activity = activity
                elif active_activity == activity:
                    active_activity = None
                else:
                    counters["unmatched_end"] += 1
                assigned_activity = activity
            elif raw_activity:
                assigned_activity = _normalize_activity(
                    raw_activity,
                    normalize_resident_prefix=normalize_resident_prefix,
                )
                counters["plain_label_rows"] += 1
            elif active_activity is not None:
                assigned_activity = active_activity
                counters["inferred_label_rows"] += 1
            else:
                assigned_activity = "Other_Activity"
                counters["other_activity_rows"] += 1

            if current_activity is None:
                current_activity = assigned_activity
                segment_start = timestamp
                segment_end = timestamp
            elif assigned_activity == current_activity:
                segment_end = timestamp
            else:
                yield ActivitySegment(
                    user_id=user_id,
                    activity=current_activity,
                    start_time=segment_start,
                    end_time=segment_end,
                )
                current_activity = assigned_activity
                segment_start = timestamp
                segment_end = timestamp

    if current_activity is not None:
        yield ActivitySegment(
            user_id=user_id,
            activity=current_activity,
            start_time=segment_start,
            end_time=segment_end,
        )


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_activity(value: str, normalize_resident_prefix: bool) -> str:
    activity = value.strip().strip('"')
    if normalize_resident_prefix:
        activity = RESIDENT_PREFIX.sub("", activity)
    return activity or "Other_Activity"


def _add_segment_to_daily_seconds(
    segment: ActivitySegment,
    daily_seconds: dict[tuple[str, str, str], float],
) -> None:
    cursor = segment.start_time
    end = segment.end_time
    while cursor.date() < end.date():
        next_midnight = datetime.combine(cursor.date() + timedelta(days=1), time.min)
        daily_seconds[
            (segment.user_id, cursor.date().isoformat(), segment.activity)
        ] += (next_midnight - cursor).total_seconds()
        cursor = next_midnight
    daily_seconds[
        (segment.user_id, cursor.date().isoformat(), segment.activity)
    ] += max(0.0, (end - cursor).total_seconds())


def _daily_seconds_to_frame(
    daily_seconds: dict[tuple[str, str, str], float],
) -> pd.DataFrame:
    rows = [
        {
            "user_id": user_id,
            "date": date,
            "activity": activity,
            "percentage": seconds / SECONDS_PER_DAY * 100.0,
        }
        for (user_id, date, activity), seconds in daily_seconds.items()
        if seconds > 0
    ]
    if not rows:
        return pd.DataFrame(columns=["user_id", "date"])

    long_frame = pd.DataFrame(rows)
    daily = long_frame.pivot_table(
        index=["user_id", "date"],
        columns="activity",
        values="percentage",
        fill_value=0.0,
        aggfunc="sum",
    ).reset_index()
    daily.columns.name = None
    feature_columns = sorted(
        column for column in daily.columns if column not in {"user_id", "date"}
    )
    return daily[["user_id", "date", *feature_columns]].sort_values(
        ["user_id", "date"]
    ).reset_index(drop=True)


def _empty_file_stats(path: Path, user_id: str) -> dict[str, object]:
    return {
        "user_id": user_id,
        "source_file": path.name,
        "parsed_rows": 0,
        "blank_rows": 0,
        "invalid_rows": 0,
        "marker_rows": 0,
        "plain_label_rows": 0,
        "inferred_label_rows": 0,
        "other_activity_rows": 0,
        "begin_while_active": 0,
        "unmatched_end": 0,
        "segment_count": 0,
    }


def _build_report(
    daily: pd.DataFrame,
    file_reports: list[dict[str, object]],
    excluded: set[str],
) -> dict[str, object]:
    feature_columns = [
        column for column in daily.columns if column not in {"user_id", "date"}
    ]
    paper_checks = _paper_table_three_checks(daily)
    return {
        "source": {
            "dataset_family": "CASAS labeled smart-home data",
            "selected_files": "hh101.csv through hh130.csv",
            "output_user_ids": "csh101 through csh130",
        },
        "preprocessing": {
            "consecutive_activity_merge": True,
            "midnight_split": True,
            "unit": "daily_duration_percentage",
            "day_seconds": SECONDS_PER_DAY,
            "missing_activity_policy": "fill_zero",
            "excluded_activities": sorted(excluded),
        },
        "result": {
            "num_users": int(daily["user_id"].nunique()) if not daily.empty else 0,
            "num_days": int(len(daily)),
            "num_activity_features": len(feature_columns),
            "activity_features": feature_columns,
            "min_date": str(daily["date"].min()) if not daily.empty else None,
            "max_date": str(daily["date"].max()) if not daily.empty else None,
            "minimum_daily_total_percentage": (
                float(daily[feature_columns].sum(axis=1).min())
                if feature_columns
                else None
            ),
            "maximum_daily_total_percentage": (
                float(daily[feature_columns].sum(axis=1).max())
                if feature_columns
                else None
            ),
        },
        "paper_reference": {
            "reported_users": 30,
            "reported_days": 2245,
            "reported_activity_features": 41,
            "table_3_spot_checks": paper_checks,
        },
        "source_file_reports": file_reports,
    }


def _paper_table_three_checks(daily: pd.DataFrame) -> list[dict[str, object]]:
    checks = [
        ("csh101", "2012-07-20", "Bathe", 0.0),
        ("csh101", "2012-07-20", "Bed_Toilet_Transition", 0.0),
        ("csh101", "2012-07-20", "Cook", 0.0),
        ("csh101", "2012-07-21", "Bathe", 1.03),
        ("csh101", "2012-07-22", "Bathe", 0.23),
        ("csh101", "2012-07-22", "Bed_Toilet_Transition", 0.29),
        ("csh101", "2012-07-22", "Cook", 0.39),
        ("csh130", "2014-07-13", "Bathe", 0.59),
        ("csh130", "2014-07-13", "Bed_Toilet_Transition", 0.39),
        ("csh130", "2014-07-14", "Bed_Toilet_Transition", 0.81),
        ("csh130", "2014-07-15", "Bed_Toilet_Transition", 0.58),
        ("csh130", "2014-07-15", "Cook", 0.2419),
    ]
    results = []
    for user_id, date, activity, expected in checks:
        selected = daily[
            (daily["user_id"] == user_id) & (daily["date"].astype(str) == date)
        ]
        actual = (
            float(selected.iloc[0][activity])
            if not selected.empty and activity in selected.columns
            else None
        )
        results.append(
            {
                "user_id": user_id,
                "date": date,
                "activity": activity,
                "expected_percentage": expected,
                "actual_percentage": actual,
                "matches_published_precision": (
                    actual is not None and abs(actual - expected) < 0.01
                ),
            }
        )
    return results
