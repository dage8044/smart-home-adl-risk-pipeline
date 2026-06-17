import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.casas_labeled_preprocessor import (
    preprocess_casas_labeled_directory,
)
from src.data.temporal_split import split_by_user_time
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the paper's CASAS labeled-data preprocessing."
    )
    parser.add_argument(
        "--config",
        default="configs/casas_paper_preprocessing.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    paths = config["paths"]
    data_config = config["data"]
    source_dir = (PROJECT_ROOT / paths["labeled_data_dir"]).resolve()
    processed_dir = ensure_dir(PROJECT_ROOT / paths["processed_dir"])
    user_numbers = range(
        int(data_config["user_number_start"]),
        int(data_config["user_number_end"]) + 1,
    )

    daily, segments, manifest, report = preprocess_casas_labeled_directory(
        labeled_data_dir=source_dir,
        user_numbers=user_numbers,
        user_file_pattern=data_config["user_file_pattern"],
        output_user_prefix=data_config["output_user_prefix"],
        exclude_activities=data_config.get("exclude_activities", []),
        normalize_resident_prefix=bool(
            data_config.get("normalize_resident_prefix", True)
        ),
    )
    train_df, test_df = split_by_user_time(
        daily,
        train_ratio=float(data_config["train_ratio"]),
    )
    window_size = int(data_config["window_size"])
    report["split"] = {
        "rule": "chronological split per user before window generation",
        "train_ratio": float(data_config["train_ratio"]),
        "window_size": window_size,
        "train_days": int(len(train_df)),
        "test_days": int(len(test_df)),
        "train_windows": _count_windows(train_df, window_size),
        "test_windows": _count_windows(test_df, window_size),
        "paper_reported_train_windows": 1145,
        "paper_reported_test_windows": 337,
    }

    daily.to_csv(processed_dir / "daily_adl.csv", index=False)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    segments.to_csv(processed_dir / "activity_segments.csv", index=False)
    manifest.to_csv(processed_dir / "source_manifest.csv", index=False)
    with (processed_dir / "preprocessing_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    result = report["result"]
    checks = report["paper_reference"]["table_3_spot_checks"]
    matched = sum(check["matches_published_precision"] for check in checks)
    print(f"Source: {source_dir}")
    print(f"Saved: {processed_dir}")
    print(
        f"users={result['num_users']} days={result['num_days']} "
        f"activities={result['num_activity_features']}"
    )
    print(f"paper_table_3_checks={matched}/{len(checks)}")


def _count_windows(daily_df, window_size: int) -> int:
    counts = daily_df.groupby("user_id").size()
    return int((counts - (window_size - 1)).clip(lower=0).sum())


if __name__ == "__main__":
    main()
