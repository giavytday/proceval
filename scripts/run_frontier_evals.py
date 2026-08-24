#!/usr/bin/env python3
"""Multi-model benchmark runner: evaluate several models and publish comparisons.

For every model in ``--models`` this script drives ``proceval eval`` (the same
engine behind the CLI) over the release dataset, falling back to the
deterministic mock replay when the model's provider API key is missing. It
then aggregates per-model metrics into ``multi_model_results.json``, renders a
multi-model overlay Pareto figure, and writes a ``LEADERBOARD.md`` comparison
table (domain accuracies, Pass@1/Pass@5, average token cost).

Usage:
    python scripts/run_frontier_evals.py --models mock-gpt,gpt-4o-mini,claude-3-5-haiku
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from collections import defaultdict  # noqa: E402
from datetime import UTC, datetime  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.progress import Progress  # noqa: E402
from rich.table import Table  # noqa: E402

from src.analytics.plots import plot_multi_model_pareto  # noqa: E402
from src.eval.client import PROVIDER_ENV_KEYS, resolve_provider  # noqa: E402
from src.eval.metrics import EvaluationReport  # noqa: E402

console = Console()

DOMAIN_DISPLAY = {"arrays": "Array", "graphs": "DAG", "automata": "DFA"}


def parse_models(raw: str) -> list[str]:
    models = [name.strip() for name in raw.split(",") if name.strip()]
    if not models:
        raise ValueError("no models specified")
    return models


def has_api_key(model_name: str) -> bool:
    """True when the provider's standard environment variable is populated."""
    provider = resolve_provider(model_name)
    return bool(__import__("os").environ.get(PROVIDER_ENV_KEYS[provider], ""))


def is_mock_model(model_name: str) -> bool:
    return model_name.lower().startswith("mock")


def sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def eval_model(
    model_name: str,
    *,
    dataset: Path,
    output_dir: Path,
    samples: int,
    strategy: str,
) -> tuple[Path, str]:
    """Run ``proceval eval`` for one model; returns (report_path, mode)."""
    use_mock = is_mock_model(model_name) or not has_api_key(model_name)
    mode = "mock" if use_mock else "live"
    report_path = output_dir / f"eval_{sanitize_model_name(model_name)}.json"

    command = [
        sys.executable,
        "-m",
        "src.cli",
        "eval",
        "--dataset",
        str(dataset),
        "--model",
        model_name,
        "--output",
        str(report_path),
        "--samples",
        str(samples),
        "--strategy",
        strategy,
    ]
    if use_mock:
        command.append("--mock")

    result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    if result.returncode != 0:
        raise RuntimeError(
            f"eval failed for {model_name!r} (exit {result.returncode}):\n{result.stderr[-2000:]}"
        )
    return report_path, mode


def summarize_report(model_name: str, mode: str, report: EvaluationReport) -> dict[str, object]:
    by_domain: dict[str, list[float]] = defaultdict(list)
    for summary in report.problems:
        by_domain[summary.domain].append(summary.accuracy)

    return {
        "model": model_name,
        "mode": mode,
        "num_problems": report.num_problems,
        "samples_per_problem": report.samples_per_problem,
        "strategy": report.strategy,
        "samples_passed": sum(p.passed_count for p in report.problems),
        "samples_total": sum(p.samples_total for p in report.problems),
        "pass_at_k": report.aggregate_pass_at_k,
        "accuracy_by_domain": {
            domain: round(sum(values) / len(values), 4) if values else 0.0
            for domain, values in sorted(by_domain.items())
        },
        "total_prompt_tokens": report.total_prompt_tokens,
        "total_completion_tokens": report.total_completion_tokens,
        "avg_tokens_per_problem": (
            round(report.total_tokens / report.num_problems) if report.num_problems else 0
        ),
        "error_counts": dict(report.error_counts),
    }


def render_leaderboard_md(rows: list[dict[str, object]], samples: int) -> str:
    """Render the markdown comparison table for LEADERBOARD.md."""
    header = (
        "| Model | Array Acc | DAG Acc | DFA Acc | Pass@1 | Pass@5 | Avg Token Cost |"
        "\n| ----- | --------- | ------- | ------- | ------ | ------ | -------------- |"
    )
    lines = [header]
    for row in rows:
        domain_acc = row["accuracy_by_domain"]  # type: ignore[index]
        pass5 = (
            f"{row['pass_at_k'].get('5', float('nan')):.1%}"  # type: ignore[union-attr]
            if samples >= 5 and "5" in row["pass_at_k"]  # type: ignore[operator]
            else "n/a"
        )
        lines.append(
            f"| {row['model']} ({row['mode']}) "  # type: ignore[index]
            f"| {domain_acc.get('arrays', 0.0):.1%} "  # type: ignore[union-attr]
            f"| {domain_acc.get('graphs', 0.0):.1%} "  # type: ignore[union-attr]
            f"| {domain_acc.get('automata', 0.0):.1%} "  # type: ignore[union-attr]
            f"| {row['pass_at_k'].get('1', 0.0):.1%} "  # type: ignore[union-attr]
            f"| {pass5} "
            f"| {row['avg_tokens_per_problem']:,} tok |"  # type: ignore[index]
        )
    generated = datetime.now(UTC).date().isoformat()
    return (
        "# proceval multi-model leaderboard\n\n"
        f"Generated {generated} by `scripts/run_frontier_evals.py` "
        f"({samples} sample(s) per problem over `artifacts/proceval_v1.jsonl`).\n\n"
        + "\n".join(lines)
        + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_frontier_evals",
        description="Evaluate multiple models over the release dataset and publish comparisons.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="mock-gpt",
        help="Comma-separated model identifiers (mock* models always run offline).",
    )
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/proceval_v1.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--strategy", type=str, default="flat")
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("docs/assets"),
        help="Directory receiving the multi-model Pareto figure.",
    )
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=Path("LEADERBOARD.md"),
        help="Destination markdown comparison table.",
    )
    args = parser.parse_args(argv)

    try:
        models = parse_models(args.models)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    if not args.dataset.exists():
        console.print(f"[red]Dataset not found:[/red] {args.dataset}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    model_reports: dict[str, EvaluationReport] = {}
    with Progress(console=console) as progress:
        task = progress.add_task("Evaluating models...", total=len(models))
        for model_name in models:
            try:
                report_path, mode = eval_model(
                    model_name,
                    dataset=args.dataset,
                    output_dir=args.output_dir,
                    samples=args.samples,
                    strategy=args.strategy,
                )
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                console.print(f"[red]Skipping {model_name}: {exc}[/red]")
                progress.advance(task)
                continue
            report = EvaluationReport.model_validate_json(report_path.read_text())
            model_reports[model_name] = report
            rows.append(summarize_report(model_name, mode, report))
            progress.advance(task)

    if not rows:
        console.print("[red]No model produced a report; nothing to aggregate.[/red]")
        return 1

    aggregate = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "samples": args.samples,
        "strategy": args.strategy,
        "models": rows,
    }
    results_path = args.output_dir / "multi_model_results.json"
    results_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    figure_path = plot_multi_model_pareto(
        model_reports, args.figures_dir / "multi_model_pareto.png"
    )
    leaderboard = render_leaderboard_md(rows, args.samples)
    args.leaderboard.write_text(leaderboard, encoding="utf-8")

    summary_table = Table(title="Multi-model results", header_style="bold cyan")
    summary_table.add_column("Model")
    summary_table.add_column("Mode")
    summary_table.add_column("Pass@1", justify="right")
    summary_table.add_column("Avg tokens", justify="right")
    for row in rows:
        summary_table.add_row(
            str(row["model"]),
            str(row["mode"]),
            f"{row['pass_at_k'].get('1', 0.0):.1%}",  # type: ignore[union-attr]
            f"{row['avg_tokens_per_problem']:,}",
        )
    console.print(summary_table)
    console.print(
        f"[bold green]Wrote:[/bold green] {results_path}, {figure_path}, {args.leaderboard}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
