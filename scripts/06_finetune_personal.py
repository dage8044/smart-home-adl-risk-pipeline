import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.finetune_personal import finetune_personalized_head
from src.utils.io import load_yaml
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/personalization.yaml")
    parser.add_argument("--user_id", required=True)
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    set_seed(int(config.get("seed", 42)))

    paths = config["paths"]
    daily_df = pd.read_csv(PROJECT_ROOT / paths["daily_adl_path"])
    metrics = finetune_personalized_head(
        daily_df=daily_df,
        user_id=args.user_id,
        config=config,
        pretrained_encoder_path=PROJECT_ROOT / paths["pretrained_encoder_path"],
        pretrained_prediction_head_path=PROJECT_ROOT / paths["pretrained_prediction_head_path"],
        output_dir=PROJECT_ROOT / paths["output_dir"],
    )
    print(metrics)


if __name__ == "__main__":
    main()

