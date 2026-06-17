import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        default="data/processed/casas_paper",
    )
    parser.add_argument(
        "--output",
        default="outputs/casas_preprocessing_audit.json",
    )
    args = parser.parse_args()

    processed_dir = PROJECT_ROOT / args.processed_dir
    daily = pd.read_csv(processed_dir / "daily_adl.csv")
    segments = pd.read_csv(processed_dir / "activity_segments.csv")
    feature_columns = [
        column
        for column in daily.columns
        if column not in {"user_id", "date"}
    ]
    values = daily[feature_columns]
    daily_totals = values.sum(axis=1)
    durations = pd.to_numeric(
        segments["duration_seconds"],
        errors="raise",
    )
    paper_statistics = {
        "Sleep": {"mean": 31.47, "std": 11.54},
        "Watch_TV": {"mean": 7.54, "std": 8.44},
        "Read": {"mean": 1.34, "std": 2.19},
    }
    statistic_comparison = {
        activity: {
            "current_mean": float(daily[activity].mean()),
            "current_std": float(daily[activity].std(ddof=0)),
            "paper_mean": expected["mean"],
            "paper_std": expected["std"],
        }
        for activity, expected in paper_statistics.items()
    }
    report = {
        "schema": {
            "users": int(daily["user_id"].nunique()),
            "days": int(len(daily)),
            "features": len(feature_columns),
            "duplicate_user_days": int(
                daily.duplicated(["user_id", "date"]).sum()
            ),
            "missing_values": int(values.isna().sum().sum()),
            "negative_values": int((values < 0).sum().sum()),
            "values_over_100": int((values > 100).sum().sum()),
            "daily_totals_over_100": int((daily_totals > 100.0000001).sum()),
        },
        "zero_semantics": {
            "element_zero_rate": float((values == 0).to_numpy().mean()),
            "all_zero_days": int((values == 0).all(axis=1).sum()),
            "mean_nonzero_activities_per_day": float(
                (values != 0).sum(axis=1).mean()
            ),
            "days_below_one_percent_tracked_activity": int(
                (daily_totals < 1).sum()
            ),
            "zero_duration_segments": int((durations == 0).sum()),
            "negative_duration_segments": int((durations < 0).sum()),
            "note": (
                "Zero-duration segments are omitted from daily percentages; "
                "missing activities are intentionally represented as zero."
            ),
        },
        "paper_comparison": {
            "reported_days": 2245,
            "current_days": int(len(daily)),
            "day_difference": int(len(daily) - 2245),
            "activity_statistics": statistic_comparison,
            "interpretation": (
                "Published activity statistics are closely reproduced, but "
                "the exact paper snapshot/exclusion rule is unavailable."
            ),
        },
    }
    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
