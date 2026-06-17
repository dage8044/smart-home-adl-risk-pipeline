import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alert.offline_alert_candidates import build_offline_alert_candidates


class OfflineAlertCandidatesTest(unittest.TestCase):
    def test_builds_risk_and_anomaly_candidates_without_dispatch(self):
        anomaly = pd.DataFrame(
            {
                "user_id": ["R001", "R002"],
                "date": ["2026-03-10", "2026-03-11"],
                "is_anomaly": [True, False],
                "z_score": [2.0, 0.0],
            }
        )
        risk = pd.DataFrame(
            {
                "user_id": ["R001", "R002"],
                "date": ["2026-03-10", "2026-03-11"],
                "risk_score": [0.8, 0.2],
            }
        )
        config = {
            "alert": {
                "emergency_risk_threshold": 0.7,
                "high_emergency_risk_threshold": 0.85,
                "combined_risk_threshold": 0.5,
                "combined_zscore_threshold": 1.0,
                "allow_anomaly_only": True,
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            summary = build_offline_alert_candidates(
                anomaly,
                risk,
                config,
                tmpdir,
            )
            candidates = pd.read_csv(
                Path(tmpdir) / "offline_alert_candidates.csv"
            )

        self.assertFalse(summary["dispatch_enabled"])
        self.assertEqual(summary["num_alert_candidates"], 1)
        self.assertEqual(candidates.iloc[0]["alert_severity"], "high")
        self.assertEqual(
            candidates.iloc[0]["dispatch_status"],
            "not_dispatched_offline_review_only",
        )


if __name__ == "__main__":
    unittest.main()
