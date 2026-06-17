import csv
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.casas_labeled_preprocessor import (
    iter_casas_activity_segments,
    preprocess_casas_labeled_directory,
)


class CasasLabeledPreprocessorTest(unittest.TestCase):
    def test_marker_labels_are_propagated_and_other_activity_is_excluded(self):
        rows = [
            ["2026-01-01", "00:00:00", "Bedroom", "ON"],
            ["2026-01-01", "01:00:00", "Kitchen", "ON", 'Cook="begin"'],
            ["2026-01-01", "01:30:00", "Kitchen", "OFF"],
            ["2026-01-01", "02:00:00", "Kitchen", "ON", "Cook"],
            ["2026-01-01", "03:00:00", "Kitchen", "OFF", 'Cook="end"'],
            ["2026-01-01", "04:00:00", "Bedroom", "ON"],
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "hh101.csv"
            _write_rows(path, rows)

            daily, segments, _, report = preprocess_casas_labeled_directory(
                tmpdir,
                user_numbers=range(101, 102),
                exclude_activities=["Other_Activity"],
            )

        self.assertEqual(list(daily.columns), ["user_id", "date", "Cook"])
        self.assertAlmostEqual(daily.loc[0, "Cook"], 2 / 24 * 100)
        self.assertEqual(set(segments["activity"]), {"Other_Activity", "Cook"})
        self.assertEqual(report["result"]["num_users"], 1)

    def test_resident_prefix_is_normalized(self):
        rows = [
            ["2026-01-01", "01:00:00", "Bedroom", "ON", 'r1.Sleep="begin"'],
            ["2026-01-01", "02:00:00", "Bedroom", "OFF", 'r1.Sleep="end"'],
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "hh101.csv"
            _write_rows(path, rows)
            segments = list(
                iter_casas_activity_segments(
                    path,
                    user_id="csh101",
                    normalize_resident_prefix=True,
                )
            )

        self.assertEqual(segments[0].activity, "Sleep")


def _write_rows(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(rows)


if __name__ == "__main__":
    unittest.main()
