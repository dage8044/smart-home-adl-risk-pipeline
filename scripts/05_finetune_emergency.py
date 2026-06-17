import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.finetune_emergency import finetune_emergency_model
from src.utils.io import load_yaml
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/emergency_finetune.yaml")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    set_seed(int(config.get("seed", 42)))

    paths = config["paths"]
    daily_df = pd.read_csv(PROJECT_ROOT / paths["ribboncare_daily_adl_path"])
    emergency_events_df = pd.read_csv(PROJECT_ROOT / paths["emergency_event_path"])

    metrics = finetune_emergency_model(
        daily_df=daily_df,
        emergency_events_df=emergency_events_df,
        config=config,
        pretrained_encoder_path=PROJECT_ROOT / paths["pretrained_encoder_path"],
        output_dir=PROJECT_ROOT / paths["output_dir"],
    )
    print(metrics)


if __name__ == "__main__":
    main()

