import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_base import train_base_model
from src.utils.io import load_yaml
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/casas_base.yaml")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    set_seed(int(config.get("seed", 42)))

    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    metrics = train_base_model(
        train_df=train_df,
        test_df=test_df,
        config=config,
        output_dir=PROJECT_ROOT / config["paths"]["output_dir"],
    )
    print(metrics)


if __name__ == "__main__":
    main()

