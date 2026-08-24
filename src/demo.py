"""Zero-config interactive demo: synthesis, live Z3 proof, mutation kill, mock eval.

``run_demo`` is fully self-contained (no network, no pre-generated data) and
writes everything through the injected ``rich`` console, so tests can capture
the transcript with ``Console(record=True)``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from z3 import Or, Solver, sat, unsat

from src.core.mutator import AstMutator, MutantOutcome, MutantStatus
from src.core.sandbox import SandboxLimits
from src.core.schema import VerifiedProblem
from src.eval.client import MockModelClient
from src.eval.metrics import EvaluationReport
from src.eval.runner import EvaluationRunner
from src.generators.graph_invariants import (
    GraphInvariantsGenerator,
    GraphVariant,
    rebuild_constraints,
)


@dataclass(frozen=True, slots=True)
class DemoSummary:
    """Programmatic summary of a demo run (for tests and scripting)."""

    problem_id: str
    variant: str
    answer: int
    z3_unique: bool
    mutants_total: int
    mutants_killed: int
    kill_score: float
    samples: int
    samples_passed: int
    pass_at_1: float


def _synthesize(console: Console, seed: int) -> VerifiedProblem:
    generator = GraphInvariantsGenerator(
        difficulty="hard",
        variants=[GraphVariant.DAG_TOPOLOGICAL_POSITION],
    )
    with console.status("[cyan]Synthesizing parameterized DAG invariant problem..."):
        problem = generator.generate(seed)
    body = Text(problem.spec.statement.strip(), overflow="fold")
    console.print(
        Panel(
            body,
            title=f"[bold]1. Synthesized[/bold] {problem.spec.id}",
            subtitle=f"variant={problem.spec.variant} seed={seed}",
            border_style="cyan",
        )
    )
    payload = problem.test_cases[0].input
    console.print(
        f"   vertices={payload['num_vertices']}  "
        f"edges={len(payload['edges'])}  "
        f"oracle answer={problem.test_cases[0].expected_output}"
    )
    return problem


def _live_z3_proof(console: Console, problem: VerifiedProblem) -> bool:
    constraints, answer_var = rebuild_constraints(problem.spec.metadata)
    solver = Solver()
    solver.set("timeout", 5000)
    solver.add(*constraints)

    expected = problem.test_cases[0].expected_output
    steps: list[tuple[str, str, str]] = []

    first_check = solver.check()
    if first_check != sat:  # pragma: no cover - construction guarantees SAT
        console.print("[red]existence check failed[/red]")
        return False
    model = solver.model()
    witness_value = int(model[answer_var].as_long())
    steps.append(("1. SAT check", "solver.check() == sat", f"witness: answer = {witness_value}"))

    blocker = Or(answer_var != witness_value)
    solver.add(blocker)
    steps.append(
        ("2. Block witness", f"add {answer_var} != {witness_value}", "model exclusion clause")
    )

    second_check = solver.check()
    unique = second_check == unsat
    verdict = "unsat -> uniqueness PROVEN" if unique else f"unexpected: {second_check}"
    steps.append(("3. Re-check", str(second_check), verdict))

    table = Table(title="2. Z3 formal proof of uniqueness", header_style="bold cyan")
    table.add_column("Step", style="bold")
    table.add_column("Solver call")
    table.add_column("Result")
    for step_name, call, result in steps:
        table.add_row(step_name, call, result)
    console.print(table)

    sexpr = " ".join(constraint.sexpr() for constraint in constraints[:3])
    if len(constraints) > 3:
        sexpr += f" ... ({len(constraints)} constraints total)"
    console.print(
        Panel(
            Text(sexpr[:600], overflow="fold"),
            title="Declarative encoding (Z3 S-expression, truncated)",
            border_style="blue",
        )
    )

    agrees = witness_value == expected
    console.print(
        f"   witness {witness_value} == brute-force oracle {expected}: "
        + ("[green]agree[/green]" if agrees else "[red]MISMATCH[/red]")
    )
    return unique and agrees


def _live_mutation_kill(console: Console, problem: VerifiedProblem) -> tuple[int, int, float]:
    mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
    table = Table(title="3. AST mutation kill log", header_style="bold cyan")
    table.add_column("Mutant", style="bold")
    table.add_column("Kind")
    table.add_column("Line", justify="right")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")

    def on_outcome(outcome: MutantOutcome) -> None:
        status_style = (
            "[red]SURVIVED[/red]"
            if outcome.status is MutantStatus.SURVIVED
            else "[green]killed[/green]"
        )
        table.add_row(
            outcome.mutant_id,
            outcome.kind.value,
            str(outcome.line),
            status_style,
            outcome.detail or "",
        )

    with Live(table, console=console, refresh_per_second=12):
        report = asyncio.run(mutator.audit_problem_stepwise(problem, on_outcome=on_outcome))
    verdict = (
        "[bold green]100% kill rate[/bold green]"
        if report.fully_killed
        else f"[bold red]{report.kill_score:.0%} kill rate -- REGRESSION[/bold red]"
    )
    console.print(
        f"   injected {report.total_mutants} mutations -> "
        f"{report.killed} killed, {report.survived} survived : {verdict}"
    )
    return report.total_mutants, report.killed, report.kill_score


def _live_mock_eval(console: Console, problem: VerifiedProblem, samples: int) -> EvaluationReport:
    client = MockModelClient({problem.spec.id: problem.spec.reference_solution})
    runner = EvaluationRunner(
        client,
        samples=samples,
        limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25),
    )
    with console.status("[cyan]Running 3-sample mock evaluation..."):
        report = asyncio.run(runner.evaluate([problem], dataset_path="<demo>"))

    table = Table(
        title="4. Mock evaluation (3 samples, deterministic replay)", header_style="bold cyan"
    )
    table.add_column("k", justify="right")
    table.add_column("Unbiased Pass@k", justify="right")
    for k in sorted(report.aggregate_pass_at_k, key=int):
        value = report.aggregate_pass_at_k[k]
        table.add_row(k, f"{value:.1%}")
    console.print(table)
    console.print(
        f"   tokens: prompt={report.total_prompt_tokens:,} "
        f"completion={report.total_completion_tokens:,} "
        f"(est. 4 chars/token)"
    )
    return report


def run_demo(console: Console, *, seed: int = 7, samples: int = 3) -> DemoSummary:
    """Execute the full four-stage demo, writing all output to ``console``."""
    console.rule("[bold cyan]proceval live demo")
    console.print(
        "Synthesize a DAG problem, prove its answer unique with Z3, kill every "
        "AST mutant of the reference solution, and score a mock model -- all "
        f"offline from seed {seed}."
    )

    problem = _synthesize(console, seed)
    z3_unique = _live_z3_proof(console, problem)
    total, killed, kill_score = _live_mutation_kill(console, problem)
    report = _live_mock_eval(console, problem, samples)

    summary = DemoSummary(
        problem_id=problem.spec.id,
        variant=problem.spec.variant,
        answer=problem.test_cases[0].expected_output,
        z3_unique=z3_unique,
        mutants_total=total,
        mutants_killed=killed,
        kill_score=kill_score,
        samples=report.samples_per_problem,
        samples_passed=sum(p.passed_count for p in report.problems),
        pass_at_1=report.aggregate_pass_at_k.get("1", 0.0),
    )
    console.print(
        Panel(
            f"problem [bold]{summary.problem_id}[/bold] · answer {summary.answer} · "
            f"Z3-unique={summary.z3_unique} · kill {summary.kill_score:.0%} · "
            f"Pass@1 {summary.pass_at_1:.0%}",
            title="[bold green]Demo complete[/bold green]",
            border_style="green",
        )
    )
    console.print(
        "Try it yourself: [bold]proceval generate[/bold], [bold]proceval audit[/bold], "
        "[bold]proceval ui[/bold]"
    )
    return summary


__all__ = ["DemoSummary", "run_demo"]
