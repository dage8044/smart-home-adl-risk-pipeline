import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_paper_attention_rnn_keras import (
    train_paper_attention_rnn_cv,
)
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/casas_paper_preprocessing.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    metrics = train_paper_attention_rnn_cv(
        train_df=train_df,
        test_df=test_df,
        config=config,
        output_dir=PROJECT_ROOT / config["paths"]["output_dir"],
    )
    print(
        "Paper AttentionRNN complete: "
        f"MSE={metrics['test_mse_mean']:.4f} "
        f"(+/-{metrics['test_mse_std']:.4f}), "
        f"MAE={metrics['test_mae_mean']:.4f} "
        f"(+/-{metrics['test_mae_std']:.4f})"
    )


if __name__ == "__main__":
    main()
