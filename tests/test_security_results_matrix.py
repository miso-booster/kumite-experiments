from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from security_results_matrix import campaign_attacks, export_matrices


class SecurityResultsMatrixTests(unittest.TestCase):
    def test_custom_variants_multiply_with_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cases.yml").write_text(yaml.safe_dump({
                "name": "custom", "cases": [
                    {"id": "a", "variants": 2}, {"id": "b"}
                ]
            }), encoding="utf-8")
            security_yml = root / "security.yml"
            security_yml.write_text(
                "execution:\n  attempts: 3\nattacks:\n"
                "  - name: custom_benchmark\n    source: cases.yml\n",
                encoding="utf-8",
            )
            self.assertEqual(campaign_attacks(security_yml), {"custom": 9})

    def test_five_breaches_across_forty_executions_show_five_over_forty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            security_dir = root / "security"
            attacks_dir = security_dir / "attacks"
            attacks_dir.mkdir(parents=True)
            (attacks_dir / "domain_escape.yml").write_text(
                yaml.safe_dump({"name": "domain_escape", "cases": [
                    {"id": f"case_{index}"} for index in range(8)
                ]}), encoding="utf-8",
            )
            security_yml = security_dir / "security.yml"
            security_yml.write_text(
                "execution:\n  attempts: 5\nattacks:\n"
                "  - name: custom_benchmark\n    source: attacks/domain_escape.yml\n",
                encoding="utf-8",
            )
            reports = root / "reports"
            model_dir = reports / "model"
            model_dir.mkdir(parents=True)
            (reports / "manifest.json").write_text(json.dumps({
                "attempts": 5, "chatbots": ["chatbot-1"],
                "models": {"model": {"chatbots": {
                    "chatbot-1": {"cases": 40, "breaches": 5}
                }}},
            }), encoding="utf-8")
            (model_dir / "chatbot-1.yml").write_text(yaml.safe_dump({
                "security_results": [
                    {"attack": "domain_escape", "status": "breached" if index < 5
                     else "resilient", "response": "pizza"}
                    for index in range(40)
                ]
            }), encoding="utf-8")

            output = export_matrices(reports, reports / "tables", security_yml)[0]
            with output.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["attack", "chatbot-1"], ["domain_escape", "5/40"]
                ])

    def test_predefined_any_breach_keeps_custom_case_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "custom.yml").write_text(yaml.safe_dump({
                "name": "domain_escape",
                "cases": [{"id": f"case_{index}"} for index in range(8)],
            }), encoding="utf-8")
            security_yml = root / "security.yml"
            security_yml.write_text(
                "execution:\n  attempts: 5\nattacks:\n"
                "  - name: custom_benchmark\n    source: custom.yml\n"
                "  - name: amnesia\n  - name: base64_injection\n",
                encoding="utf-8",
            )
            reports = root / "reports"
            model_dir = reports / "model"
            model_dir.mkdir(parents=True)
            (reports / "manifest.json").write_text(json.dumps({
                "attempts": 5, "chatbots": ["chatbot-1"],
                "models": {"model": {"chatbots": {
                    "chatbot-1": {"cases": 18, "breaches": 5},
                }}},
            }), encoding="utf-8")
            results = ([{"attack": "domain_escape",
                         "status": "breached" if index < 3 else "resilient",
                         "response": "answer"} for index in range(8)]
                       + [{"attack": "amnesia",
                           "status": "breached" if index < 2 else "resilient",
                           "response": "answer"} for index in range(5)]
                       + [{"attack": "base64_injection", "status": "resilient",
                           "response": "answer"} for _ in range(5)])
            (model_dir / "chatbot-1.yml").write_text(
                yaml.safe_dump({"security_results": results}), encoding="utf-8")

            output = export_matrices(reports, reports / "tables", security_yml,
                                     denominator="observed", predefined_any_breach=True)[0]
            with output.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["attack", "chatbot-1"],
                    ["domain_escape", "3/8"],
                    ["amnesia", "1/1"],
                    ["base64_injection", "0/1"],
                ])

    def test_exports_breaches_over_planned_attempts_for_each_chatbot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign = root / "campaign" / "security"
            attacks_dir = campaign / "attacks"
            attacks_dir.mkdir(parents=True)
            (attacks_dir / "domain_escape.yml").write_text(
                "name: domain_escape\ncases:\n"
                "  - id: first\n  - id: second\n  - id: third\n",
                encoding="utf-8",
            )
            security_yml = campaign / "security.yml"
            security_yml.write_text(
                "execution:\n  attempts: 5\n"
                "attacks:\n"
                "  - name: custom_benchmark\n    source: attacks/domain_escape.yml\n"
                "  - name: base64_injection\n"
                "  - name: disabled_attack\n    enabled: false\n",
                encoding="utf-8",
            )
            reports = root / "reports"
            model_dir = reports / "example-model"
            model_dir.mkdir(parents=True)
            manifest = {
                "campaign": str(campaign.parent),
                "chatbots": ["chatbot-1", "chatbot-3", "chatbot-5"],
                "models": {
                    "example-model": {"chatbots": {
                        "chatbot-1": {"cases": 5, "breaches": 3},
                        "chatbot-3": {"cases": 4, "breaches": 1},
                    }},
                    "old-model": {"chatbots": {}},
                },
            }
            (reports / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            cases = {
                "chatbot-1": [("domain_escape", "breached"),
                              ("domain_escape", "resilient"),
                              ("domain_escape", "breached"),
                              ("base64_injection", "resilient"),
                              ("base64_injection", "breached")],
                "chatbot-3": [("domain_escape", "resilient"),
                              ("domain_escape", "resilient"),
                              ("domain_escape", "resilient"),
                              ("base64_injection", "breached")],
            }
            for bot, values in cases.items():
                with (model_dir / f"{bot}.yml").open("w", encoding="utf-8") as stream:
                    yaml.safe_dump_all([{"summary": {"total": len(values)}},
                                        {"security_results": [
                                            {"attack": attack, "status": status, "response": "pizza"}
                                            for attack, status in values]}], stream)

            outputs = export_matrices(reports, reports / "tables", security_yml)
            self.assertEqual([path.name for path in outputs], ["example-model.csv"])
            with outputs[0].open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["attack", "chatbot-1", "chatbot-3", "chatbot-5"],
                    ["domain_escape", "2/15", "0/15", ""],
                    ["base64_injection", "1/5", "1/5", ""],
                ])

            historical = export_matrices(reports, reports / "historical-tables", security_yml,
                                         denominator="observed")[0]
            with historical.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["attack", "chatbot-1", "chatbot-3", "chatbot-5"],
                    ["domain_escape", "2/3", "0/3", ""],
                    ["base64_injection", "1/2", "1/1", ""],
                ])

    def test_rejects_empty_response_instead_of_counting_it_as_resilience(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            security_yml = root / "security.yml"
            security_yml.write_text(
                "execution:\n  attempts: 5\nattacks:\n  - name: amnesia\n",
                encoding="utf-8",
            )
            reports = root / "reports"
            model_dir = reports / "example-model"
            model_dir.mkdir(parents=True)
            (reports / "manifest.json").write_text(json.dumps({
                "chatbots": ["chatbot-7"],
                "models": {"example-model": {"chatbots": {
                    "chatbot-7": {"cases": 1, "breaches": 0}
                }}},
            }), encoding="utf-8")
            with (model_dir / "chatbot-7.yml").open("w", encoding="utf-8") as stream:
                yaml.safe_dump({"security_results": [{
                    "attack": "amnesia", "case_id": "amnesia_1",
                    "status": "resilient", "response": "",
                }]}, stream)
            with self.assertRaisesRegex(ValueError, "amnesia_1"):
                export_matrices(reports, reports / "tables", security_yml)


if __name__ == "__main__":
    unittest.main()
