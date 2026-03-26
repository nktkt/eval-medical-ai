"""CLI for RPAD/RRAD evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
def main() -> None:
    """RPAD/RRAD: Evaluate medical AI diagnostics against multiple experts."""


@main.command()
@click.option("--hardness", "-H", default=0.0, type=float, help="Hardness H∈[0,1]")
def demo(hardness: float) -> None:
    """Run demo evaluation with synthetic medical cases."""
    from eval_medical_ai.types import Case, DiagnosisBag
    from eval_medical_ai.metrics import RPADCalculator
    from eval_medical_ai.match import MatchFunction

    cases = [
        Case("case_1",
             DiagnosisBag.from_strings(["acute pancreatitis", "cholecystitis", "gastritis"]),
             [
                 DiagnosisBag.from_strings(["acute pancreatitis", "biliary colic", "peptic ulcer"]),
                 DiagnosisBag.from_strings(["pancreatitis acute", "cholecystitis", "gastritis"]),
                 DiagnosisBag.from_strings(["acute pancreatitis", "gastritis", "duodenitis"]),
             ]),
        Case("case_2",
             DiagnosisBag.from_strings(["pneumonia", "bronchitis", "pleurisy"]),
             [
                 DiagnosisBag.from_strings(["community pneumonia", "acute bronchitis", "pleurisy"]),
                 DiagnosisBag.from_strings(["pneumonia", "bronchitis", "pleural effusion"]),
                 DiagnosisBag.from_strings(["viral pneumonia", "bronchitis", "pleurisy"]),
             ]),
    ]

    calc = RPADCalculator(MatchFunction(threshold=0.4))
    result = calc.compute(cases, hardness=hardness)

    table = Table(title="RPAD/RRAD Results")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for k, v in result.summary().items():
        table.add_row(k, str(v))
    console.print(table)


if __name__ == "__main__":
    main()
