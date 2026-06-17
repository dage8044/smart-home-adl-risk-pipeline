import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.casas_loader import load_casas_events
from src.data.daily_adl_builder import build_daily_adl_table
from src.data.event_merger import merge_consecutive_activities
from src.data.temporal_split import split_by_user_time
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/casas_base.yaml")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    processed_dir = ensure_dir(PROJECT_ROOT / config["paths"]["processed_dir"])

    events = load_casas_events(
        PROJECT_ROOT / config["paths"]["raw_data_dir"],
        user_id_default=config["data"].get("user_id_default", "casas_user"),
    )
    segments = merge_consecutive_activities(events)
    daily = build_daily_adl_table(
        segments,
        exclude_activities=config["data"].get("exclude_activities", []),
    )
    train_df, test_df = split_by_user_time(daily, train_ratio=float(config["data"]["train_ratio"]))

    daily.to_csv(processed_dir / "daily_adl.csv", index=False)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    print(f"Saved daily ADL outputs to {processed_dir}")


if __name__ == "__main__":
    main()

