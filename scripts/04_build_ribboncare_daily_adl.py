import argparse
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.daily_adl_builder import build_daily_adl_table
from src.data.event_merger import merge_consecutive_activities
from src.data.ribboncare_adapter import (
    align_daily_adl_to_reference,
    validate_daily_adl_feature_contract,
)
from src.data.ribboncare_loader import load_activity_mapping, load_ribboncare_events
from src.data.temporal_split import split_by_user_time
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ribboncare_adapter.yaml")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    paths = config["paths"]
    data_config = config["data"]

    mapping_yaml = load_yaml(PROJECT_ROOT / paths["activity_mapping_path"])
    activity_mapping = load_activity_mapping(mapping_yaml)

    events = load_ribboncare_events(
        PROJECT_ROOT / paths["raw_data_dir"],
        activity_mapping=activity_mapping,
        user_id_default=data_config.get("user_id_default", "ribboncare_user"),
        require_activity_label=bool(data_config.get("require_activity_label", True)),
    )
    segments = merge_consecutive_activities(events)
    daily = build_daily_adl_table(
        segments,
        exclude_activities=data_config.get("exclude_activities", []),
    )

    processed_dir = ensure_dir(PROJECT_ROOT / paths["processed_dir"])
    daily.to_csv(processed_dir / "daily_adl_unaligned.csv", index=False)

    validation_report = {
        "aligned_to_casas_reference": False,
        "feature_contract": None,
        "activity_mapping_version": mapping_yaml.get("version"),
    }

    casas_reference_path = PROJECT_ROOT / paths["casas_daily_adl_path"]
    if bool(data_config.get("enforce_casas_feature_contract", True)) and casas_reference_path.exists():
        casas_reference = pd.read_csv(casas_reference_path, nrows=1)
        reference_columns = list(casas_reference.columns)
        output_daily = align_daily_adl_to_reference(daily, reference_columns)
        contract = validate_daily_adl_feature_contract(output_daily, reference_columns)
        validation_report["aligned_to_casas_reference"] = True
        validation_report["feature_contract"] = contract
        if not contract["is_valid"]:
            raise ValueError(f"Ribboncare daily ADL failed feature contract: {contract['errors']}")
    else:
        output_daily = daily

    output_daily.to_csv(processed_dir / "daily_adl.csv", index=False)
    train_df, test_df = split_by_user_time(
        output_daily,
        train_ratio=float(data_config.get("train_ratio", 0.7)),
    )
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    _write_empty_emergency_events_if_missing(processed_dir)
    with (processed_dir / "adapter_validation.json").open("w", encoding="utf-8") as file:
        json.dump(validation_report, file, indent=2)

    print(f"Saved Ribboncare daily ADL outputs to {processed_dir}")


def _write_empty_emergency_events_if_missing(processed_dir: Path) -> None:
    event_path = processed_dir / "emergency_events.csv"
    if event_path.exists():
        return
    columns = ["user_id", "event_date", "event_type", "data_start_date", "data_end_date"]
    pd.DataFrame(columns=columns).to_csv(event_path, index=False)


if __name__ == "__main__":
    main()
