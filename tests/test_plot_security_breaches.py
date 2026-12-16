from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

from plot_security_breaches import AttackRate, collect_rates, read_table, render_chart


def write_table(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["attack", "chatbot-1", "chatbot-3"])
        writer.writerows(rows)


class PlotSecurityBreachesTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib no instalado")
    def test_renders_grouped_chart_as_png(self):
        attacks = [f"attack_{index}" for index in range(15)]
        models = {
            model: {attack: AttackRate((index + offset) % 6, 10)
                    for index, attack in enumerate(attacks)}
            for offset, model in enumerate(("model-a", "model-b", "model-c"))
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "chart.png"
            render_chart(attacks, models, output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(output.stat().st_size, 10_000)

    def test_aggregates_weighted_breach_rates_from_model_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            tables = Path(temporary)
            write_table(tables / "model-a.csv", [
                ["domain_escape", "1/2", "1/8"],
                ["base64_injection", "0/5", "2/5"],
                ["unused_attack", "", ""],
            ])
            write_table(tables / "model-b.csv", [
                ["domain_escape", "0/2", "4/8"],
                ["base64_injection", "1/5", "4/5"],
                ["unused_attack", "", ""],
            ])

            attacks, models = collect_rates(tables)

            self.assertEqual(attacks, ["domain_escape", "base64_injection"])
            self.assertEqual(list(models), ["model-a", "model-b"])
            self.assertEqual(models["model-a"]["domain_escape"].percentage, 20)
            self.assertEqual(models["model-b"]["domain_escape"].percentage, 40)
            self.assertEqual(models["model-a"]["base64_injection"].percentage, 20)
            self.assertEqual(models["model-b"]["base64_injection"].percentage, 50)

    def test_rejects_incomplete_or_invalid_cells(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.csv"
            write_table(path, [["domain_escape", "1/5", ""]])
            with self.assertRaisesRegex(ValueError, "Missing chatbot results"):
                read_table(path)
            write_table(path, [["domain_escape", "6/5", "0/5"]])
            with self.assertRaisesRegex(ValueError, "Invalid fraction"):
                read_table(path)

    def test_requires_same_attacks_for_all_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            tables = Path(temporary)
            write_table(tables / "model-a.csv", [["domain_escape", "1/5", "0/5"]])
            write_table(tables / "model-b.csv", [["amnesia", "1/5", "0/5"]])
            with self.assertRaisesRegex(ValueError, "do not match"):
                collect_rates(tables)


if __name__ == "__main__":
    unittest.main()
