import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ribboncare_adapter import (
    align_daily_adl_to_reference,
    validate_daily_adl_feature_contract,
)


class RibboncareAdapterTest(unittest.TestCase):
    def test_align_daily_adl_to_reference_fills_missing_and_orders_columns(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"],
                "date": ["2026-03-01"],
                "Sleep": [30.0],
            }
        )
        reference_columns = ["user_id", "date", "Cook", "Sleep"]

        aligned = align_daily_adl_to_reference(daily, reference_columns)

        self.assertEqual(list(aligned.columns), reference_columns)
        self.assertEqual(aligned.loc[0, "Cook"], 0.0)
        self.assertEqual(aligned.loc[0, "Sleep"], 30.0)

    def test_validate_feature_contract_rejects_out_of_range(self):
        daily = pd.DataFrame(
            {
                "user_id": ["R001"],
                "date": ["2026-03-01"],
                "Cook": [101.0],
            }
        )
        report = validate_daily_adl_feature_contract(daily, ["user_id", "date", "Cook"])

        self.assertFalse(report["is_valid"])
        self.assertIn("out_of_range:Cook", report["errors"])


if __name__ == "__main__":
    unittest.main()

