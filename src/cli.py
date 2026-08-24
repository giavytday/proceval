"""Typer CLI for proceval: generate, re-verify, and mutation-audit benchmark datasets."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from src.core.mutator import AstMutator
from src.core.sandbox import SandboxLimits
from src.core.schema import (
    BenchmarkBatch,
    DifficultyLevel,
    VerifiedProblem,
    utcnow,
)
from src.core.verifier import Z3Verifier
from src.eval.client import BaseModelClient
from src.eval.metrics import EvaluationReport
from src.eval.search import TrajectoryStrategy
from src.exporters.hf_dataset import HfExportError, export_hf_parquet
from src.exporters.jsonl import export_batch, load_dataset
from src.generators import available_domains, create_generator
from src.generators.array_invariants import rebuild_constraints as rebuild_arrays
from src.generators.base import GenerationError
from src.generators.graph_invariants import rebuild_constraints as rebuild_graphs
from src.generators.state_machine import rebuild_constraints as rebuild_automata

_REBUILDERS = {
    "arrays": rebuild_arrays,
    "graphs": rebuild_graphs,
    "automata": rebuild_automata,
}

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Procedural benchmark generation with Z3-verified problem instances.",
)
console = Console()
error_console = Console(stderr=True)


@app.command()
def generate(
    num_samples: Annotated[
        int,
        typer.Option("--num-samples", "-n", min=1, help="Number of problems to generate."),
    ] = 10,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination JSONL dataset path."),
    ] = Path("dataset.jsonl"),
    domain: Annotated[
        str,
        typer.Option("--domain", "-d", help="Generator domain (e.g. 'arrays')."),
    ] = "arrays",
    seed: Annotated[
        int | None,
        typer.Option("--seed", "-s", help="Base seed for reproducible generation."),
    ] = None,
    min_length: Annotated[
        int | None,
        typer.Option(
            "--min-length",
            min=1,
            help="Override the tier's minimum instance size.",
        ),
    ] = None,
    max_length: Annotated[
        int | None,
        typer.Option(
            "--max-length",
            min=1,
            help="Override the tier's maximum instance size (domain caps apply).",
        ),
    ] = None,
    max_value: Annotated[
        int, typer.Option("--max-value", min=1, help="Inclusive upper bound on element values.")
    ] = 9,
    difficulty: Annotated[
        str,
        typer.Option(
            "--difficulty",
            "-t",
            case_sensitive=False,
            help="Difficulty tier scaling instance sizes.",
        ),
    ] = "medium",
) -> None:
    """Generate formally verified benchmark problems into a JSONL dataset."""
    registered = available_domains()
    if domain not in registered:
        error_console.print(
            f"[red]Unknown domain[/red] {domain!r}. Available domains: {', '.join(registered)}"
        )
        raise typer.Exit(code=1)

    try:
        tier = DifficultyLevel.from_value(difficulty)
    except ValueError as exc:
        error_console.print(f"[red]Invalid difficulty:[/red] {exc}")
        raise typer.Exit(code=1) from None

    try:
        generator = create_generator(
            domain,
            min_length=min_length,
            max_length=max_length,
            max_value=max_value,
            difficulty=tier,
        )
    except ValueError as exc:
        error_console.print(f"[red]Invalid configuration:[/red] {exc}")
        raise typer.Exit(code=1) from None

    problems: list[VerifiedProblem] = []
    failures: list[tuple[int, str]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating verified benchmarks...", total=num_samples)
        for offset in range(num_samples):
            sample_seed = (seed + offset) if seed is not None else offset
            try:
                problems.append(generator.generate(sample_seed))
            except GenerationError as exc:
                failures.append((sample_seed, str(exc)))
            finally:
                progress.advance(task)

    batch = BenchmarkBatch(
        batch_id=uuid.uuid4().hex[:12],
        domain=domain,
        generator_name=generator.name,
        created_at=utcnow(),
        problems=problems,
    )
    dataset_path = export_batch(batch, output.expanduser())

    variants: dict[str, int] = {}
    for problem in problems:
        key = problem.spec.variant
        variants[key] = variants.get(key, 0) + 1

    table = _summary_table(
        domain, generator.name, batch, variants, failures, dataset_path, tier.value
    )
    console.print(table)

    if failures:
        failure_lines = "\n".join(
            f"[yellow]seed {failed_seed}:[/yellow] {reason}" for failed_seed, reason in failures[:5]
        )
        more = f"\n... and {len(failures) - 5} more" if len(failures) > 5 else ""
        console.print(
            Panel(
                f"{failure_lines}{more}",
                title=f"[yellow]{len(failures)} instance(s) rejected during verification",
                border_style="yellow",
            )
        )


def _summary_table(
    domain: str,
    generator_name: str,
    batch: BenchmarkBatch,
    variants: dict[str, int],
    failures: list[tuple[int, str]],
    dataset_path: Path,
    difficulty: str = "medium",
) -> Table:
    variant_text = ", ".join(f"{name}: {count}" for name, count in sorted(variants.items())) or "-"
    size_bytes = dataset_path.stat().st_size if dataset_path.exists() else 0
    table = Table(title="Batch Summary", show_header=False, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Domain", domain)
    table.add_row("Generator", generator_name)
    table.add_row("Difficulty tier", difficulty)
    table.add_row("Batch ID", batch.batch_id)
    table.add_row("Problems emitted", str(batch.num_problems))
    table.add_row("Variants", variant_text)
    unique_label = "[green]yes[/green]" if batch.all_verified_unique else "[red]no[/red]"
    table.add_row("All proven unique", unique_label)
    table.add_row("Mean verification time", f"{batch.mean_verification_ms:.2f} ms")
    table.add_row("Rejected during generation", str(len(failures)))
    table.add_row("Dataset", str(dataset_path))
    table.add_row("Dataset size", f"{size_bytes:,} bytes")
    return table


@app.command()
def verify(
    dataset: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="JSONL dataset path.")
    ],
    timeout_ms: Annotated[
        int, typer.Option("--timeout-ms", min=1, help="Z3 timeout per problem in milliseconds.")
    ] = Z3Verifier.DEFAULT_TIMEOUT_MS,
) -> None:
    """Re-verify every stored problem in a JSONL dataset against Z3."""
    try:
        problems = load_dataset(dataset)
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load dataset:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if not problems:
        error_console.print("[yellow]Dataset contains no problems.[/yellow]")
        raise typer.Exit(code=0)

    verifier = Z3Verifier(timeout_ms=timeout_ms)
    mismatches = 0

    results_table = Table(title=f"Re-verification of {dataset}", header_style="bold cyan")
    results_table.add_column("Problem ID", overflow="fold")
    results_table.add_column("Variant")
    results_table.add_column("Stored")
    results_table.add_column("Recomputed")
    results_table.add_column("Verdict")

    for problem in problems:
        recomputed_status = "error"
        try:
            rebuilder = _REBUILDERS.get(problem.spec.domain)
            if rebuilder is None:
                raise ValueError(f"no rebuilder registered for domain {problem.spec.domain!r}")
            constraints, answer_var = rebuilder(problem.spec.metadata)
            outcome = verifier.find_unique_solution(constraints, [answer_var])
            recomputed_status = f"{outcome.result.status}/unique={outcome.result.unique}"
            witness_matches = bool(
                problem.test_cases
                and outcome.witness is not None
                and set(outcome.witness.values()) == {problem.test_cases[0].expected_output}
            )
            agrees = (
                outcome.result.status == "sat" and outcome.result.unique is True and witness_matches
            )
        except Exception as exc:  # noqa: BLE001 - report any reconstruction failure per row
            agrees = False
            recomputed_status = f"error: {exc}"

        verdict = "[green]ok[/green]" if agrees else "[red]mismatch[/red]"
        if not agrees:
            mismatches += 1
        results_table.add_row(
            problem.spec.id,
            problem.spec.variant,
            f"{problem.verification.status}/unique={problem.verification.unique}",
            recomputed_status,
            verdict,
        )

    console.print(results_table)
    if mismatches:
        error_console.print(
            f"[red]{mismatches} of {len(problems)} problem(s) failed re-verification.[/red]"
        )
        raise typer.Exit(code=1)
    console.print(f"[green]All {len(problems)} problem(s) re-verified successfully.[/green]")


@app.command()
def audit(
    dataset: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="JSONL dataset path.")
    ],
    mutant_timeout: Annotated[
        float,
        typer.Option(
            "--mutant-timeout",
            min=0.1,
            help="Wall-clock seconds before a mutant is killed as timed out.",
        ),
    ] = 1.0,
) -> None:
    """Run AST mutation fuzzing over every problem and report kill scores."""
    try:
        problems = load_dataset(dataset)
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load dataset:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if not problems:
        error_console.print("[yellow]Dataset contains no problems.[/yellow]")
        raise typer.Exit(code=0)

    mutator = AstMutator(limits=SandboxLimits(cpu_seconds=mutant_timeout, grace_seconds=0.25))
    reports: list = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Mutation auditing reference solutions...", total=len(problems))

        def advance(_completed: int) -> None:
            progress.advance(task)

        reports = asyncio.run(mutator.audit_many(problems, progress_callback=advance))

    results_table = Table(title=f"Mutation Audit of {dataset}", header_style="bold cyan")
    results_table.add_column("Problem ID", overflow="fold")
    results_table.add_column("Variant")
    results_table.add_column("Mutants", justify="right")
    results_table.add_column("Killed", justify="right")
    results_table.add_column("Survived", justify="right")
    results_table.add_column("Kill Score", justify="right")
    results_table.add_column("Verdict")

    total_mutants = 0
    total_killed = 0
    failures = 0
    for report in reports:
        passed = report.fully_killed
        if not passed:
            failures += 1
        total_mutants += report.total_mutants
        total_killed += report.killed
        score_label = (
            "[green]100%[/green]"
            if report.kill_score == 1.0
            else f"[red]{report.kill_score:.0%}[/red]"
        )
        results_table.add_row(
            report.problem_id,
            report.variant,
            str(report.total_mutants),
            str(report.killed),
            str(report.survived),
            score_label,
            "[green]PASS[/green]" if passed else "[red]FAIL[/red]",
        )
    console.print(results_table)

    overall = (total_killed / total_mutants) if total_mutants else 1.0
    summary_color = "green" if failures == 0 else "red"
    console.print(
        Panel(
            f"[{summary_color}]Overall kill score: {overall:.1%} "
            f"({total_killed}/{total_mutants} mutants killed across {len(reports)} problems)"
            f"[/{summary_color}]",
            title="Mutation Summary",
            border_style=summary_color,
        )
    )

    surviving_lines: list[str] = []
    for report in reports:
        for survivor in report.survivors:
            surviving_lines.append(
                f"[red]{report.problem_id}[/red] {survivor.mutant_id} "
                f"(line {survivor.line}, {survivor.kind.value}): {survivor.description}"
            )
    if surviving_lines:
        shown = "\n".join(surviving_lines[:10])
        more = f"\n... and {len(surviving_lines) - 10} more" if len(surviving_lines) > 10 else ""
        console.print(
            Panel(
                f"{shown}{more}",
                title="[red]Surviving mutants weaken test power",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)


@app.command(name="eval")
def evaluate(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            "-d",
            exists=True,
            dir_okay=False,
            readable=True,
            help="JSONL dataset path.",
        ),
    ],
    model: Annotated[
        str, typer.Option("--model", "-m", help="Model name sent to the API / recorded in results.")
    ] = "mock-gpt",
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination JSON file for the evaluation report."),
    ] = Path("eval_results.json"),
    samples: Annotated[
        int, typer.Option("--samples", "-n", min=1, help="Completions sampled per problem.")
    ] = 5,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Use the deterministic offline MockModelClient."),
    ] = False,
    base_url: Annotated[
        str,
        typer.Option(
            "--base-url",
            envvar="OPENAI_BASE_URL",
            help="OpenAI-compatible API base URL (ignored with --mock).",
        ),
    ] = "https://api.openai.com/v1",
    api_key: Annotated[
        str,
        typer.Option("--api-key", envvar="OPENAI_API_KEY", help="API key (ignored with --mock)."),
    ] = "",
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, help="Max parallel sandbox executions.")
    ] = 4,
    exec_timeout: Annotated[
        float, typer.Option("--exec-timeout", min=0.1, help="Sandbox CPU seconds per sample.")
    ] = 5.0,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            case_sensitive=False,
            help="Sampling strategy: flat | best-of-n | sequential-repair.",
        ),
    ] = "flat",
    max_turns: Annotated[
        int,
        typer.Option(
            "--max-turns",
            min=0,
            help="Repair turns (sequential-repair only).",
        ),
    ] = 3,
) -> None:
    """Evaluate a model against a generated dataset and write a JSON report."""
    try:
        problems = load_dataset(dataset)
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load dataset:[/red] {exc}")
        raise typer.Exit(code=1) from None
    if not problems:
        error_console.print("[yellow]Dataset contains no problems.[/yellow]")
        raise typer.Exit(code=0)

    if mock:
        from src.eval.client import MockModelClient

        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        client: BaseModelClient = MockModelClient(solutions, model_name=model)
    else:
        from src.eval.client import OpenAICompatibleClient

        client = OpenAICompatibleClient(model, base_url=base_url, api_key=api_key)

    try:
        selected_strategy = TrajectoryStrategy(strategy)
    except ValueError:
        known = ", ".join(s.value for s in TrajectoryStrategy)
        error_console.print(f"[red]Unknown strategy[/red] {strategy!r}; expected one of: {known}")
        raise typer.Exit(code=1) from None

    limits = SandboxLimits(cpu_seconds=exec_timeout, grace_seconds=0.5)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Evaluating {model}...", total=len(problems))

        def advance(completed: int) -> None:
            progress.advance(task)

        if selected_strategy is TrajectoryStrategy.FLAT:
            from src.eval.runner import EvaluationRunner

            runner = EvaluationRunner(
                client,
                samples=samples,
                limits=limits,
                concurrency=concurrency,
            )
            evaluation_report = asyncio.run(
                runner.evaluate(problems, dataset_path=str(dataset), progress_callback=advance)
            )
        else:
            from src.eval.search import SearchRunner

            search_runner = SearchRunner(client, limits=limits, concurrency=concurrency)
            evaluation_report = asyncio.run(
                search_runner.evaluate(
                    problems,
                    selected_strategy,
                    samples=samples,
                    max_repair_turns=max_turns,
                    dataset_path=str(dataset),
                    progress_callback=advance,
                )
            )

    output.expanduser().parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(output).expanduser()
    report_path.write_text(evaluation_report.model_dump_json(indent=2), encoding="utf-8")

    overall = evaluation_report.aggregate_pass_at_k.get("1", 0.0)
    passed_total = sum(problem.passed_count for problem in evaluation_report.problems)
    sample_total = sum(problem.samples_total for problem in evaluation_report.problems)
    all_passed = all(
        problem.passed_count == problem.samples_total for problem in evaluation_report.problems
    )
    console.print(
        Panel(
            f"[green]Pass@1: {overall:.1%}[/green] ({passed_total}/{sample_total} samples passed)\n"
            f"Report written to [bold]{report_path}[/bold]",
            title=f"Evaluation complete -- {model}",
            border_style="green" if all_passed else "yellow",
        )
    )


@app.command()
def report(
    results: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Evaluation JSON path."),
    ],
) -> None:
    """Render a Rich summary of an evaluation report."""
    try:
        evaluation = EvaluationReport.model_validate_json(results.read_text(encoding="utf-8"))
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load evaluation report:[/red] {exc}")
        raise typer.Exit(code=1) from None

    overview = Table(title="Evaluation Overview", show_header=False, header_style="bold cyan")
    overview.add_column("Metric", style="bold")
    overview.add_column("Value")
    overview.add_row("Model", evaluation.model_name)
    overview.add_row("Dataset", evaluation.dataset_path)
    overview.add_row("Problems", str(evaluation.num_problems))
    overview.add_row("Samples per problem", str(evaluation.samples_per_problem))
    total_samples = sum(p.samples_total for p in evaluation.problems)
    total_passed = sum(p.passed_count for p in evaluation.problems)
    overview.add_row("Samples passed", f"{total_passed}/{total_samples}")
    if total_samples:
        share = total_passed / total_samples
        overview.add_row("Raw sample pass rate", f"{share:.1%}")
    overview.add_row("Peak child memory", f"{evaluation.peak_memory_mb:.1f} MB")
    console.print(overview)

    if evaluation.aggregate_pass_at_k:
        pass_table = Table(title="Unbiased Pass@k", header_style="bold cyan")
        pass_table.add_column("k", justify="right")
        pass_table.add_column("Pass@k", justify="right")
        for key in sorted(evaluation.aggregate_pass_at_k, key=int):
            value = evaluation.aggregate_pass_at_k[key]
            color = "green" if value >= 0.75 else "yellow" if value >= 0.35 else "red"
            pass_table.add_row(key, f"[{color}]{value:.1%}[/{color}]")
        console.print(pass_table)

    latency_table = Table(title="Latency (ms)", show_header=False, header_style="bold cyan")
    latency_table.add_column("Kind", style="bold")
    latency_table.add_column("mean")
    latency_table.add_column("p50")
    latency_table.add_column("p95")
    for label, summary in (
        ("Completion", evaluation.completion_latency),
        ("Execution", evaluation.execution_latency),
    ):
        latency_table.add_row(
            label,
            f"{summary.mean_ms:.1f}",
            f"{summary.p50_ms:.1f}",
            f"{summary.p95_ms:.1f}",
        )
    console.print(latency_table)

    if evaluation.error_counts:
        errors_table = Table(title="Failure Breakdown", header_style="bold cyan")
        errors_table.add_column("Category")
        errors_table.add_column("Count", justify="right")
        errors_table.add_column("Share", justify="right")
        failure_total = sum(evaluation.error_counts.values())
        for category in sorted(evaluation.error_counts, key=lambda c: -evaluation.error_counts[c]):
            count = evaluation.error_counts[category]
            errors_table.add_row(category, str(count), f"{count / failure_total:.1%}")
        console.print(errors_table)

    problem_table = Table(title="Per-Problem Results", header_style="bold cyan")
    problem_table.add_column("Problem ID", overflow="fold")
    problem_table.add_column("Difficulty")
    problem_table.add_column("Passed", justify="right")
    problem_table.add_column("Top Failure")
    for problem in evaluation.problems:
        top_failure = "-"
        counts: dict[str, int] = {}
        for outcome in problem.outcomes:
            if not outcome.passed:
                counts[outcome.status] = counts.get(outcome.status, 0) + 1
        if counts:
            top_failure = max(counts.items(), key=lambda item: item[1])[0]
        verdict_color = "green" if problem.passed_count == problem.samples_total else "red"
        problem_table.add_row(
            problem.problem_id,
            problem.difficulty,
            f"[{verdict_color}]{problem.passed_count}/{problem.samples_total}[/{verdict_color}]",
            top_failure,
        )
    console.print(problem_table)


@app.command(name="export-hf")
def export_hf(
    dataset: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="JSONL dataset path.")
    ],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Directory receiving the Parquet shard.")
    ] = Path("./hf_export"),
) -> None:
    """Export a dataset to Hugging Face-compatible Parquet files."""
    try:
        problems = load_dataset(dataset)
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load dataset:[/red] {exc}")
        raise typer.Exit(code=1) from None
    if not problems:
        error_console.print("[yellow]Dataset contains no problems.[/yellow]")
        raise typer.Exit(code=0)

    try:
        parquet_path = export_hf_parquet(problems, output_dir.expanduser())
    except HfExportError as exc:
        error_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    columns_table = Table(title="Hugging Face Export", show_header=False, header_style="bold cyan")
    columns_table.add_column("Key", style="bold")
    columns_table.add_column("Value")
    columns_table.add_row("Parquet shard", str(parquet_path))
    columns_table.add_row("Rows", str(len(problems)))
    columns_table.add_row("Size", f"{parquet_path.stat().st_size:,} bytes")
    columns_table.add_row(
        "Columns",
        ", ".join(
            (
                "id",
                "domain",
                "difficulty",
                "prompt",
                "canonical_solution",
                "test_cases",
                "entry_point",
            )
        ),
    )
    console.print(columns_table)


@app.command()
def plot(
    results: Annotated[
        Path,
        typer.Option(
            "--results",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Evaluation report JSON path.",
        ),
    ],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Directory receiving the figures.")
    ] = Path("./figures"),
    dataset: Annotated[
        Path | None,
        typer.Option(
            "--dataset",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Dataset used for the mutation-vs-accuracy figure "
            "(defaults to the dataset recorded in the report).",
        ),
    ] = None,
) -> None:
    """Render compute-Pareto, failure-heatmap, and mutation-correlation figures."""
    try:
        evaluation = EvaluationReport.model_validate_json(results.read_text(encoding="utf-8"))
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load evaluation report:[/red] {exc}")
        raise typer.Exit(code=1) from None

    from src.analytics.plots import MutationAccuracyPoint, save_report_figures

    mutation_points = None
    dataset_path = dataset if dataset is not None else Path(evaluation.dataset_path)
    accuracy_by_id = {problem.problem_id: problem.accuracy for problem in evaluation.problems}
    if dataset_path.exists():
        console.print("[bold]Running mutation audits for verification-strength plot...[/bold]")
        try:
            audited_problems = load_dataset(dataset_path)
            mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
            audit_reports = asyncio.run(mutator.audit_many(audited_problems))
            mutation_points = [
                MutationAccuracyPoint(
                    problem_id=audit_report.problem_id,
                    domain=audit_report.domain,
                    kill_score=(
                        audit_report.killed / audit_report.total_mutants
                        if audit_report.total_mutants
                        else 1.0
                    ),
                    accuracy=accuracy_by_id.get(audit_report.problem_id, 0.0),
                )
                for audit_report in audit_reports
                if audit_report.total_mutants > 0
            ]
        except (ValueError, FileNotFoundError) as exc:
            error_console.print(f"[yellow]Mutation figure skipped:[/yellow] {exc}")
    else:
        error_console.print(
            f"[yellow]Mutation figure skipped:[/yellow] dataset {dataset_path} not found."
        )

    produced = save_report_figures(evaluation, output_dir.expanduser(), mutation_points)

    figures_table = Table(title=f"Figures written to {output_dir}", header_style="bold cyan")
    figures_table.add_column("Figure")
    figures_table.add_column("Path")
    for name, path in produced.items():
        figures_table.add_row(name, str(path))
    console.print(figures_table)


@app.command(name="push-hf")
def push_hf(
    dataset: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="JSONL dataset path.")
    ],
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Target Hub dataset repo, e.g. 'user/proceval-v1'.")
    ],
    private: Annotated[
        bool, typer.Option("--private", help="Create the repository as private.")
    ] = False,
    token: Annotated[
        str | None,
        typer.Option("--token", envvar="HF_TOKEN", help="Hub token (defaults to $HF_TOKEN)."),
    ] = None,
    dataset_name: Annotated[
        str, typer.Option("--dataset-name", help="Card title for the dataset card.")
    ] = "proceval-dataset",
) -> None:
    """Upload a dataset to the Hugging Face Hub with a generated dataset card."""
    try:
        problems = load_dataset(dataset)
    except (ValueError, FileNotFoundError) as exc:
        error_console.print(f"[red]Failed to load dataset:[/red] {exc}")
        raise typer.Exit(code=1) from None
    if not problems:
        error_console.print("[yellow]Dataset contains no problems.[/yellow]")
        raise typer.Exit(code=0)

    from src.exporters.hf_publisher import HfPublishError, publish_dataset

    try:
        with console.status(f"Uploading {len(problems)} problem(s) to {repo_id}..."):
            url = publish_dataset(
                problems,
                repo_id=repo_id,
                private=private,
                token=token,
                dataset_name=dataset_name,
            )
    except HfPublishError as exc:
        error_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    upload_table = Table(title="Hugging Face Upload", show_header=False, header_style="bold cyan")
    upload_table.add_column("Key", style="bold")
    upload_table.add_column("Value")
    upload_table.add_row("Repository", repo_id)
    upload_table.add_row("Visibility", "private" if private else "public")
    upload_table.add_row("Problems", str(len(problems)))
    upload_table.add_row("URL", url)
    console.print(upload_table)


@app.command()
def ui(
    dataset: Annotated[
        Path | None,
        typer.Option(
            "--dataset",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Dataset to preload into the Problem Explorer.",
        ),
    ] = None,
    results: Annotated[
        Path | None,
        typer.Option(
            "--results",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Evaluation report to preload into the Leaderboard.",
        ),
    ] = None,
    port: Annotated[
        int, typer.Option("--port", min=1, max=65535, help="Port for the Streamlit server.")
    ] = 8501,
) -> None:
    """Launch the interactive Streamlit dashboard."""
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("streamlit") is None:
        error_console.print(
            '[red]Streamlit is not installed.[/red] Install with pip install "proceval[ui]"'
        )
        raise typer.Exit(code=1)

    app_path = Path(__file__).with_name("ui").joinpath("app.py").resolve()
    if not app_path.exists():
        error_console.print(f"[red]Dashboard module not found at {app_path}[/red]")
        raise typer.Exit(code=1)

    env = os.environ.copy()
    if dataset is not None:
        env["PROCEVAL_UI_DATASET"] = str(dataset.expanduser().resolve())
    if results is not None:
        env["PROCEVAL_UI_RESULTS"] = str(results.expanduser().resolve())

    console.print(f"[bold cyan]Launching proceval dashboard[/bold cyan] on port {port}")
    raise typer.Exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.port",
                str(port),
                "--server.headless",
                "true",
            ],
            env=env,
        )
    )


@app.command()
def demo(
    seed: Annotated[
        int, typer.Option("--seed", "-s", help="Seed driving the on-the-fly synthesis.")
    ] = 7,
    samples: Annotated[
        int, typer.Option("--samples", "-n", min=1, help="Mock evaluation samples.")
    ] = 3,
) -> None:
    """Live, self-contained walkthrough: synthesize, prove, mutate, evaluate."""
    from src.demo import run_demo

    run_demo(console, seed=seed, samples=samples)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    app()
