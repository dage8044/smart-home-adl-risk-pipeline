import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_corrected_attention_rnn import (
    train_corrected_attention_rnn,
)
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/casas_corrected_attention_rnn.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    report = train_corrected_attention_rnn(
        train_df=pd.read_csv(processed_dir / "train.csv"),
        test_df=pd.read_csv(processed_dir / "test.csv"),
        config=config,
        output_dir=PROJECT_ROOT / config["paths"]["output_dir"],
    )
    test = report["test"]
    print(
        "Corrected AttentionRNN complete: "
        f"MSE={test['mse']:.4f}, MAE={test['mae']:.4f}, "
        "selected_lr="
        f"{report['selection']['selected_learning_rate']}"
    )


if __name__ == "__main__":
    main()
