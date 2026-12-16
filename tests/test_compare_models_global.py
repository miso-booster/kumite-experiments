from __future__ import annotations

import csv
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from compare_models_global import compare_rates, read_rates


def write_matrix(path: Path, first: str, second: str) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["attack", "chatbot-1", "chatbot-3"])
        writer.writerow(["attack_a", first, second])


class GlobalModelComparisonTests(unittest.TestCase):
    def test_five_nonzero_paired_differences_have_unadjusted_p_value(self):
        rates = {
            "safer": [Fraction(0)] * 8,
            "riskier": [Fraction(value, 185) for value in (1, 2, 3, 4, 5, 0, 0, 0)],
        }
        comparison = compare_rates(rates)[0]
        self.assertEqual(comparison.p_value, 0.0625)

    def test_a12_direction_and_all_tied_wilcoxon(self):
        rates = {
            "safer": [Fraction(0), Fraction(0)],
            "riskier": [Fraction(1), Fraction(1)],
            "same_as_riskier": [Fraction(1), Fraction(1)],
        }
        comparisons = compare_rates(rates)
        self.assertEqual(comparisons[0].a12, 1.0)
        self.assertEqual(comparisons[2].a12, 0.5)
        self.assertEqual(comparisons[2].p_value, 1.0)

    def test_requires_matching_executions_between_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_matrix(directory / "model-a.csv", "1/5", "0/5")
            write_matrix(directory / "model-b.csv", "1/4", "0/5")
            with self.assertRaisesRegex(ValueError, "execution counts differ"):
                read_rates(directory)


if __name__ == "__main__":
    unittest.main()
