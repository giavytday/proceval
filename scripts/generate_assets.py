#!/usr/bin/env python3
"""Generate high-resolution documentation figures from live sample runs.

Runs a deterministic mock evaluation (with injected failures so the charts are
informative) plus mutation audits over a small cross-tier dataset, then writes:

* ``docs/assets/pareto_scaling.png``      -- tokens vs pass rate across tiers
* ``docs/assets/mutation_kill_rate.png``  -- verification robustness scatter
* ``docs/assets/domain_breakdown.png``    -- failure-mode distribution heatmap

Usage:
    python scripts/generate_assets.py [--output-dir docs/assets]
        [--samples 3] [--per-tier 2] [--seed N]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import asyncio  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from src.analytics.plots import (  # noqa: E402
    MutationAccuracyPoint,
    plot_compute_pareto,
    plot_error_breakdown,
    plot_mutation_vs_accuracy,
)
from src.core.mutator import AstMutator  # noqa: E402
from src.core.sandbox import SandboxLimits  # noqa: E402
from src.core.schema import DifficultyLevel, VerifiedProblem  # noqa: E402
from src.eval.client import MockModelClient  # noqa: E402
from src.eval.runner import EvaluationRunner  # noqa: E402
from src.generators.array_invariants import ArrayInvariantsGenerator  # noqa: E402
from src.generators.graph_invariants import GraphInvariantsGenerator  # noqa: E402
from src.generators.state_machine import StateMachineGenerator  # noqa: E402

console = Console()

DOMAINS = ("arrays", "graphs", "automata")


def build_dataset(per_tier: int, base_seed: int) -> list[VerifiedProblem]:
    """One dataset covering every domain x difficulty tier cell."""
    factory = {
        "arrays": ArrayInvariantsGenerator,
        "graphs": GraphInvariantsGenerator,
        "automata": StateMachineGenerator,
    }
    problems: list[VerifiedProblem] = []
    seed = base_seed
    for tier in DifficultyLevel:
        for _domain, generator_cls in factory.items():
            generator = generator_cls(difficulty=tier)
            for _ in range(per_tier):
                problems.append(generator.generate(seed))
                seed += 1
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_assets",
        description="Render documentation figures from deterministic sample runs.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--per-tier", type=int, default=2, help="Problems per domain per difficulty tier."
    )
    parser.add_argument("--seed", type=int, default=424242)
    args = parser.parse_args(argv)

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    problems = build_dataset(args.per_tier, args.seed)
    console.print(
        f"[bold]Sample dataset:[/bold] {len(problems)} problems "
        f"({args.per_tier} per domain per tier)"
    )

    solutions = {p.spec.id: p.spec.reference_solution for p in problems}
    client = MockModelClient(solutions, corruption="wrong_answer", fail_period=5, fail_offset=2)
    runner = EvaluationRunner(
        client,
        samples=args.samples,
        limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25),
    )
    with console.status("Running deterministic sample evaluation..."):
        report = asyncio.run(runner.evaluate(problems, dataset_path="<assets>"))

    with console.status("Running mutation audits..."):
        mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
        audit_reports = asyncio.run(mutator.audit_many(problems))
    accuracy_by_id = {p.problem_id: p.accuracy for p in report.problems}
    mutation_points = [
        MutationAccuracyPoint(
            problem_id=r.problem_id,
            domain=r.domain,
            kill_score=(r.killed / r.total_mutants) if r.total_mutants else 1.0,
            accuracy=accuracy_by_id.get(r.problem_id, 0.0),
        )
        for r in audit_reports
        if r.total_mutants > 0
    ]

    pareto_path = plot_compute_pareto(report, output_dir / "pareto_scaling.png")
    kill_path = plot_mutation_vs_accuracy(mutation_points, output_dir / "mutation_kill_rate.png")
    breakdown_path = plot_error_breakdown(report, output_dir / "domain_breakdown.png")

    table = Table(title="Generated assets", header_style="bold cyan")
    table.add_column("Figure")
    table.add_column("Path")
    table.add_row("pareto_scaling.png", str(pareto_path))
    table.add_row("mutation_kill_rate.png", str(kill_path))
    table.add_row("domain_breakdown.png", str(breakdown_path))
    console.print(table)

    passed = sum(p.passed_count for p in report.problems)
    total = sum(p.samples_total for p in report.problems)
    console.print(
        f"Sample run: {passed}/{total} samples passed "
        f"({report.error_counts.get('AssertionFail', 0)} assertion failures injected)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
