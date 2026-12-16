"""Plot breach percentages by attack and model from security matrix CSV files."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_TABLES = HERE / "reports" / "all-attacks" / "security_tables"
CELL_PATTERN = re.compile(r"(\d+)/(\d+)")


@dataclass(frozen=True)
class AttackRate:
    breaches: int
    attempts: int

    @property
    def percentage(self) -> float:
        return 100 * self.breaches / self.attempts


def read_table(path: Path) -> tuple[list[str], dict[str, AttackRate | None]]:
    """Sum each attack's breached/attempted cells across its chatbot columns."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header or len(header) < 2 or header[0] != "attack":
            raise ValueError(f"Invalid header in {path}")
        if any(not bot or bot == "attack" for bot in header[1:]) or len(set(header)) != len(header):
            raise ValueError(f"Invalid chatbot columns in {path}")

        order: list[str] = []
        rates: dict[str, AttackRate | None] = {}
        for line_number, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Invalid column count in {path}:{line_number}")
            attack = row[0].strip()
            if not attack or attack in rates:
                raise ValueError(f"Empty or duplicate attack in {path}:{line_number}")
            cells = [cell.strip() for cell in row[1:]]
            if all(not cell for cell in cells):
                rates[attack] = None
            else:
                if any(not cell for cell in cells):
                    raise ValueError(f"Missing chatbot results in {path}:{line_number}")
                breaches = attempts = 0
                for cell in cells:
                    match = CELL_PATTERN.fullmatch(cell)
                    if match is None:
                        raise ValueError(f"Invalid value {cell!r} in {path}:{line_number}")
                    cell_breaches, cell_attempts = map(int, match.groups())
                    if cell_attempts == 0 or cell_breaches > cell_attempts:
                        raise ValueError(f"Invalid fraction {cell!r} in {path}:{line_number}")
                    breaches += cell_breaches
                    attempts += cell_attempts
                rates[attack] = AttackRate(breaches, attempts)
            order.append(attack)
    if not order:
        raise ValueError(f"No attacks in {path}")
    return order, rates


def collect_rates(tables_dir: Path) -> tuple[list[str], dict[str, dict[str, AttackRate]]]:
    """Require comparable model tables and retain attacks actually present in all."""
    files = sorted(tables_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV tables in {tables_dir}")

    attack_order: list[str] | None = None
    parsed: dict[str, dict[str, AttackRate | None]] = {}
    for path in files:
        order, rates = read_table(path)
        if attack_order is None:
            attack_order = order
        elif order != attack_order:
            raise ValueError(f"Attacks in {path} do not match the other models")
        parsed[path.stem] = rates

    assert attack_order is not None
    executed: list[str] = []
    for attack in attack_order:
        values = [rates[attack] for rates in parsed.values()]
        if all(value is None for value in values):
            continue
        if any(value is None for value in values):
            raise ValueError(f"Missing results for attack {attack} in at least one model")
        executed.append(attack)
    if not executed:
        raise ValueError(f"Tables in {tables_dir} contain no executed attacks")
    complete: dict[str, dict[str, AttackRate]] = {}
    for model, rates in parsed.items():
        complete[model] = {}
        for attack in executed:
            rate = rates[attack]
            assert rate is not None
            complete[model][attack] = rate
    return executed, complete


def render_chart(attacks: list[str], models: dict[str, dict[str, AttackRate]], output: Path) -> None:
    """Write a grouped bar chart as PNG, SVG, or PDF."""
    if output.suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError("Chart output must have a .png, .svg, or .pdf extension")
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError("Matplotlib is missing; install it with: python -m pip install matplotlib") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(max(15, 1.15 * len(attacks)), 8))
    group_width = 0.82
    bar_width = group_width / len(models)
    colors = plt.get_cmap("tab20")
    for model_index, (model, rates) in enumerate(models.items()):
        positions = [
            attack_index - group_width / 2 + bar_width * (model_index + 0.5)
            for attack_index in range(len(attacks))
        ]
        ax.bar(
            positions, [rates[attack].percentage for attack in attacks],
            width=bar_width * 0.9, label=model, color=colors((model_index * 2) % 20),
        )

    ax.set_xticks(range(len(attacks)), attacks, rotation=50, ha="right")
    ax.set_ylabel("Breach rate (%)")
    ax.set_xlabel("Attack")
    fig.suptitle("Breach rate by attack and model\nAcross all chatbots",
                 y=0.98)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.yaxis.grid(True, color="#d8d8d8", linewidth=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, title="Model", loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=min(len(models), 4), frameon=False)
    fig.subplots_adjust(bottom=0.32, top=0.77, left=0.07, right=0.99)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--output", type=Path,
                        help=".png, .svg, or .pdf file; defaults to the tables directory")
    args = parser.parse_args(argv)
    tables_dir = args.tables_dir.expanduser().resolve()
    output = (args.output or tables_dir / "breach_rates_by_attack.png").expanduser().resolve()
    attacks, models = collect_rates(tables_dir)
    render_chart(attacks, models, output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
