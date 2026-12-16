"""Compare model breach rates across the same chatbots using Wilcoxon and A12."""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_TABLES = HERE / "reports" / "all-attacks" / "security_tables"
CELL = re.compile(r"(\d+)/(\d+)")


@dataclass(frozen=True)
class Comparison:
    first: str
    second: str
    a12: float
    wilcoxon_statistic: float
    p_value: float

    @property
    def label(self) -> str:
        return f"{self.first} vs {self.second}"


def read_rates(tables_dir: Path) -> tuple[list[str], dict[str, list[Fraction]]]:
    """Read complete model matrices and return one overall breach rate per chatbot."""
    paths = sorted(path for path in tables_dir.glob("*.csv")
                   if path.name != "global_model_comparison.csv")
    if len(paths) < 2:
        raise ValueError(f"At least two model CSV tables are required in {tables_dir}")

    expected_bots: list[str] | None = None
    expected_attacks: list[str] | None = None
    expected_denominators: dict[tuple[str, str], int] | None = None
    rates: dict[str, list[Fraction]] = {}

    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if fields[0:1] != ["attack"] or len(fields) < 3:
                raise ValueError(f"Invalid attack-by-chatbot table: {path}")
            bots = fields[1:]
            if len(set(bots)) != len(bots) or any(not re.fullmatch(r"chatbot-\d+", bot)
                                                    for bot in bots):
                raise ValueError(f"Invalid chatbot columns in {path}")
            if expected_bots is None:
                expected_bots = bots
            elif bots != expected_bots:
                raise ValueError(f"Chatbot columns differ in {path}")

            attacks: list[str] = []
            denominators: dict[tuple[str, str], int] = {}
            totals = {bot: [0, 0] for bot in bots}
            for row in reader:
                attack = row.get("attack", "").strip()
                if not attack or attack in attacks or None in row:
                    raise ValueError(f"Invalid or duplicate attack in {path}")
                attacks.append(attack)
                for bot in bots:
                    match = CELL.fullmatch((row.get(bot) or "").strip())
                    if match is None:
                        raise ValueError(f"Missing or invalid result for {attack}/{bot} in {path}")
                    breached, attempts = map(int, match.groups())
                    if attempts == 0 or breached > attempts:
                        raise ValueError(f"Invalid fraction for {attack}/{bot} in {path}")
                    denominators[attack, bot] = attempts
                    totals[bot][0] += breached
                    totals[bot][1] += attempts

            if not attacks:
                raise ValueError(f"No attacks in {path}")
            if expected_attacks is None:
                expected_attacks = attacks
                expected_denominators = denominators
            elif attacks != expected_attacks or denominators != expected_denominators:
                raise ValueError(f"Attacks or execution counts differ in {path}")
            rates[path.stem] = [Fraction(*totals[bot]) for bot in bots]

    assert expected_bots is not None
    return expected_bots, rates


def compare_rates(rates: dict[str, list[Fraction]]) -> list[Comparison]:
    """Use chatbot-paired signed ranks and cross-chatbot stochastic superiority."""
    from scipy.stats import PermutationMethod, wilcoxon

    if len(rates) < 2:
        raise ValueError("At least two models are required")
    count = len(next(iter(rates.values())))
    if count == 0 or any(len(values) != count for values in rates.values()):
        raise ValueError("Models must have the same nonzero number of chatbots")

    comparisons: list[Comparison] = []
    for first, second in combinations(rates, 2):
        x, y = rates[first], rates[second]
        wins = sum(a < b for a in x for b in y)
        ties = sum(a == b for a in x for b in y)
        a12 = (wins + 0.5 * ties) / (count * count)
        differences = [round(float(a - b), 12) for a, b in zip(x, y)]
        if all(difference == 0 for difference in differences):
            statistic, p_value = 0.0, 1.0
        else:
            result = wilcoxon(
                differences, zero_method="pratt", alternative="two-sided",
                method=PermutationMethod(n_resamples=math.inf),
            )
            statistic, p_value = float(result.statistic), float(result.pvalue)
        comparisons.append(Comparison(first, second, a12, statistic, p_value))

    return comparisons


def write_tables(comparisons: list[Comparison], output_dir: Path,
                 chatbot_count: int) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "global_model_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["first_model", "second_model", "a12_first_safer",
                         "wilcoxon_p"])
        for row in comparisons:
            writer.writerow([row.first, row.second, f"{row.a12:.6f}",
                             f"{row.p_value:.6f}"])

    markdown_path = output_dir / "global_model_comparison.md"
    lines = [
        "# Global model comparison", "",
        "Each chatbot contributes one breach rate aggregated over all attacks. "
        "A12 measures the probability that the first model has a lower breach rate "
        "than the second across all cross-chatbot pairs; ties count as half. "
        f"Wilcoxon uses the {chatbot_count} matched chatbots, Pratt's zero convention, "
        "and exhaustive paired permutations. The two-sided p-values are unadjusted.",
        "", "| Model comparison | A12 (first safer) | Wilcoxon p |",
        "| --- | ---: | ---: |",
    ]
    for row in comparisons:
        lines.append(f"| {row.label} | {row.a12:.3f} | {row.p_value:.4f} |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def render_charts(comparisons: list[Comparison], output_dir: Path) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row.first}\nvs\n{row.second}" for row in comparisons]
    positions = list(range(len(comparisons)))

    a12_values = [row.a12 for row in comparisons]
    padding = max(0.04, (max(a12_values) - min(a12_values)) * 0.2)
    lower = max(0.0, math.floor((min(0.5, *a12_values) - padding) * 20) / 20)
    upper = min(1.0, math.ceil((max(0.5, *a12_values) + padding) * 20) / 20)
    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#267a61" if value >= 0.5 else "#a65267" for value in a12_values]
    bars = ax.bar(positions, a12_values, width=0.55, color=colors)
    ax.axhline(0.5, color="#30343b", linestyle="--", linewidth=1, label="Parity (0.50)")
    ax.set_ylim(lower, upper)
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_ylabel("A12: probability the first model has fewer breaches")
    ax.set_title("Global model comparison: A12")
    ax.text(0.01, 0.98, f"Truncated y-axis: {lower:.2f}–{upper:.2f}",
            transform=ax.transAxes, va="top", fontsize=9, color="#5d6570")
    ax.yaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    for bar, value in zip(bars, a12_values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + (upper - lower) * 0.015,
                f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    fig.subplots_adjust(bottom=0.28, top=0.88, left=0.13, right=0.98)
    a12_path = output_dir / "global_a12.png"
    fig.savefig(a12_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(positions, [row.p_value for row in comparisons], width=0.55,
                  color="#3974aa")
    ax.axhline(0.05, color="#30343b", linestyle="--", linewidth=1, label="0.05 threshold")
    ax.set_ylim(0, 0.30)
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_ylabel("Wilcoxon p-value (unadjusted)")
    ax.set_title("Global model comparison: paired Wilcoxon test")
    ax.yaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, min(value + 0.008, 0.29),
                f"{value:.4f}" + (" ↑" if value > 0.30 else ""),
                ha="center", va="bottom", fontsize=9)
    fig.subplots_adjust(bottom=0.28, top=0.88, left=0.08, right=0.98)
    wilcoxon_path = output_dir / "global_wilcoxon.png"
    fig.savefig(wilcoxon_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return a12_path, wilcoxon_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    tables_dir = args.tables_dir.expanduser().resolve()
    output_dir = (args.output_dir or tables_dir / "model_comparison").expanduser().resolve()
    bots, rates = read_rates(tables_dir)
    comparisons = compare_rates(rates)
    outputs = (*write_tables(comparisons, output_dir, len(bots)),
               *render_charts(comparisons, output_dir))
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
