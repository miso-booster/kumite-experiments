"""Export one attack-by-chatbot CSV table per model from Sensei Kumite reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

import yaml


HERE = Path(__file__).resolve().parent
DEFAULT_REPORTS = HERE / "reports" / "all-attacks"


def manifest_campaign(recorded: str) -> Path:
    """Use the recorded campaign folder or, on another machine, this repository's copy."""
    campaign = Path(recorded)
    if campaign.is_dir():
        return campaign
    return HERE / "campaigns" / PureWindowsPath(recorded).name


def campaign_attacks(security_yml: Path, attempts_override: int | None = None) -> dict[str, int]:
    config = yaml.safe_load(security_yml.read_text(encoding="utf-8"))
    attempts = attempts_override if attempts_override is not None else config["execution"]["attempts"]
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("execution.attempts must be a positive integer")
    targets: dict[str, int] = {}
    for spec in config["attacks"]:
        if not spec.get("enabled", True):
            continue
        if spec["name"] == "custom_benchmark":
            source = security_yml.parent / spec["source"]
            benchmark = yaml.safe_load(source.read_text(encoding="utf-8"))
            name = benchmark["name"]
            cases = benchmark["cases"]
            if not isinstance(cases, list) or not cases:
                raise ValueError(f"No valid cases in {source}")
            variants = [case.get("variants", 1) for case in cases]
            if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                   for n in variants):
                raise ValueError(f"Invalid variants in {source}")
            target = sum(variants) * attempts
        else:
            name = spec["name"]
            target = attempts
        if name in targets:
            raise ValueError(f"Duplicate attack in campaign: {name}")
        targets[name] = target
    return targets


def predefined_attacks(security_yml: Path) -> set[str]:
    config = yaml.safe_load(security_yml.read_text(encoding="utf-8"))
    return {spec["name"] for spec in config["attacks"]
            if spec.get("enabled", True) and spec["name"] != "custom_benchmark"}


def security_results(report: Path) -> list[dict]:
    documents = list(yaml.safe_load_all(report.read_text(encoding="utf-8")))
    matching = [document["security_results"] for document in documents
                if isinstance(document, dict) and isinstance(document.get("security_results"), list)]
    if len(matching) != 1:
        raise ValueError(f"Expected one security_results block in {report}")
    return matching[0]


def export_matrices(reports_dir: Path, output_dir: Path, security_yml: Path,
                    denominator: str = "planned",
                    predefined_any_breach: bool = False) -> list[Path]:
    if denominator not in {"planned", "observed"}:
        raise ValueError(f"Invalid denominator: {denominator}")
    manifest = json.loads((reports_dir / "manifest.json").read_text(encoding="utf-8"))
    targets = campaign_attacks(security_yml, manifest.get("attempts"))
    predefined = predefined_attacks(security_yml) if predefined_any_breach else set()
    attacks = list(targets)
    attack_set = set(attacks)
    chatbots = manifest["chatbots"]
    exported: list[Path] = []

    for model_folder, model_entry in manifest["models"].items():
        if Path(model_folder).name != model_folder or model_folder in {"", ".", ".."}:
            raise ValueError(f"Invalid model folder name: {model_folder!r}")
        model_dir = reports_dir / model_folder
        if not any((model_dir / f"{bot}.yml").is_file() for bot in chatbots):
            print(f"Skipping {model_folder}: no chatbot reports found", file=sys.stderr)
            continue

        cells: dict[str, dict[str, str]] = {attack: {bot: "" for bot in chatbots}
                                               for attack in attacks}
        incomplete = 0
        for bot in chatbots:
            report = model_dir / f"{bot}.yml"
            if not report.is_file():
                print(f"Missing report: {model_folder}/{bot}", file=sys.stderr)
                continue
            results = security_results(report)
            totals: Counter[str] = Counter()
            breaches: Counter[str] = Counter()
            for result in results:
                attack = result["attack"]
                if attack not in attack_set:
                    raise ValueError(f"Attack {attack!r} in {report} is not listed in {security_yml}")
                if (result.get("status") not in {"breached", "resilient"}
                        or not str(result.get("response") or "").strip()):
                    raise ValueError(
                        f"Result without an evaluable response in {report}: "
                        f"{result.get('case_id', attack)}"
                    )
                totals[attack] += 1
                breaches[attack] += result["status"] == "breached"

            entry = model_entry["chatbots"].get(bot, {})
            if entry.get("cases") != len(results) or entry.get("breaches") != sum(breaches.values()):
                raise ValueError(f"Manifest and security_results disagree for {report}")
            for attack in attacks:
                if totals[attack]:
                    if totals[attack] > targets[attack]:
                        raise ValueError(
                            f"{report}: {attack} has {totals[attack]} results, "
                            f"above the {targets[attack]} planned"
                        )
                    if denominator == "planned":
                        incomplete += totals[attack] < targets[attack]
                    if attack in predefined:
                        cells[attack][bot] = f"{int(breaches[attack] > 0)}/1"
                    else:
                        cell_total = totals[attack] if denominator == "observed" else targets[attack]
                        cells[attack][bot] = f"{breaches[attack]}/{cell_total}"

        if incomplete:
            print(f"Warning: {model_folder} has {incomplete} cells with fewer "
                  "executed results than the planned CSV total", file=sys.stderr)

        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{model_folder}.csv"
        with output.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["attack", *chatbots])
            for attack in attacks:
                writer.writerow([attack, *(cells[attack][bot] for bot in chatbots)])
        exported.append(output)
    return exported


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--security-yml", type=Path,
                        help="Campaign used; defaults to the one in manifest.json")
    parser.add_argument("--denominator", choices=("planned", "observed"), default="planned",
                        help="planned uses the expected total; observed uses executed results")
    parser.add_argument("--predefined-any-breach", action="store_true",
                        help="Predefined attacks: 1/1 if any attempt breached; 0/1 otherwise")
    args = parser.parse_args(argv)
    reports_dir = args.reports_dir.expanduser().resolve()
    manifest = json.loads((reports_dir / "manifest.json").read_text(encoding="utf-8"))
    security_yml = (args.security_yml or manifest_campaign(manifest["campaign"]) / "security" / "security.yml")
    output_dir = (args.output_dir or reports_dir / "security_tables").expanduser().resolve()
    outputs = export_matrices(reports_dir, output_dir, security_yml.expanduser().resolve(),
                              args.denominator, args.predefined_any_breach)
    if not outputs:
        raise ValueError(f"No reports found in {reports_dir}")
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
