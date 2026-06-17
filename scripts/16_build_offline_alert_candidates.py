import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alert.offline_alert_candidates import build_offline_alert_candidates
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/offline_alert_candidates.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    paths = config["paths"]
    anomaly_df = _read_optional_csv(PROJECT_ROOT / paths["anomaly_path"])
    risk_df = _read_optional_csv(PROJECT_ROOT / paths["risk_score_path"])
    summary = build_offline_alert_candidates(
        anomaly_df=anomaly_df,
        risk_df=risk_df,
        config=config,
        output_dir=PROJECT_ROOT / paths["output_dir"],
    )
    print(summary)


def _read_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


if __name__ == "__main__":
    main()
