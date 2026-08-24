#!/usr/bin/env python3
"""Build the curated ``proceval-v1.0`` standard benchmark release.

Generates a balanced problem set across all domains and difficulty tiers,
gates the release on 100% Z3 uniqueness AND a 100% AST-mutation kill rate,
then exports JSONL plus Hugging Face Parquet artifacts with a manifest.

Usage:
    python scripts/build_benchmark.py --samples-per-domain 100 --output-dir ./proceval-v1.0
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402 -- imports follow the sys.path bootstrap
import asyncio  # noqa: E402
import json  # noqa: E402
from datetime import UTC, datetime  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.progress import Progress  # noqa: E402
from rich.table import Table  # noqa: E402

from src.core.mutator import AstMutator  # noqa: E402
from src.core.sandbox import SandboxLimits  # noqa: E402
from src.core.schema import DifficultyLevel, VerifiedProblem  # noqa: E402
from src.core.verifier import Z3Verifier  # noqa: E402
from src.exporters.hf_dataset import export_hf_parquet  # noqa: E402
from src.exporters.jsonl import export_batch, make_batch  # noqa: E402
from src.generators.base import GenerationError  # noqa: E402

console = Console()

DOMAINS: tuple[str, ...] = ("arrays", "graphs", "automata")
RELEASE_NAME = "proceval-v1.0"


def _distribute(total: int, buckets: int) -> list[int]:
    """Split ``total`` across ``buckets`` as evenly as possible."""
    base, remainder = divmod(max(total, 0), buckets)
    return [base + (1 if index < remainder else 0) for index in range(buckets)]


def _build_generators() -> dict[str, dict[DifficultyLevel, object]]:
    from src.generators.array_invariants import ArrayInvariantsGenerator
    from src.generators.graph_invariants import GraphInvariantsGenerator
    from src.generators.state_machine import StateMachineGenerator

    factory = {
        "arrays": ArrayInvariantsGenerator,
        "graphs": GraphInvariantsGenerator,
        "automata": StateMachineGenerator,
    }
    built: dict[str, dict[DifficultyLevel, object]] = {}
    for domain, generator_cls in factory.items():
        built[domain] = {tier: generator_cls(difficulty=tier) for tier in DifficultyLevel}
    return built


def generate_problems(samples_per_domain: int, base_seed: int) -> list[VerifiedProblem]:
    """Generate the balanced cross-product of domains and difficulty tiers."""
    generators = _build_generators()
    per_tier = _distribute(samples_per_domain, len(DifficultyLevel))
    problems: list[VerifiedProblem] = []
    seen_ids: set[str] = set()
    seed_counter = iter(range(base_seed, base_seed + 10_000_000))

    total = sum(per_tier) * len(DOMAINS)
    with Progress(console=console) as progress:
        task = progress.add_task("Generating verified problems...", total=total)
        for domain in DOMAINS:
            for tier, quota in zip(DifficultyLevel, per_tier, strict=True):
                emitted = 0
                attempts = 0
                max_attempts = max(quota * 25, 50)
                while emitted < quota and attempts < max_attempts:
                    attempts += 1
                    seed = next(seed_counter)
                    generator = generators[domain][tier]
                    try:
                        problem = generator.generate(seed)  # type: ignore[attr-defined]
                    except GenerationError:
                        continue
                    if problem.spec.id in seen_ids:
                        continue
                    seen_ids.add(problem.spec.id)
                    problems.append(problem)
                    emitted += 1
                    progress.advance(task)
    return problems


def verify_uniqueness(problems: list[VerifiedProblem], timeout_ms: int) -> tuple[int, int]:
    """Re-prove uniqueness for every problem; returns (passed, total)."""
    from src.generators.array_invariants import rebuild_constraints as rebuild_arrays
    from src.generators.graph_invariants import rebuild_constraints as rebuild_graphs
    from src.generators.state_machine import rebuild_constraints as rebuild_automata

    rebuilder = {
        "arrays": rebuild_arrays,
        "graphs": rebuild_graphs,
        "automata": rebuild_automata,
    }
    verifier = Z3Verifier(timeout_ms=timeout_ms)
    passed = 0
    for problem in problems:
        constraints, answer_var = rebuilder[problem.spec.domain](problem.spec.metadata)
        outcome = verifier.find_unique_solution(constraints, [answer_var])
        if (
            outcome.result.status == "sat"
            and outcome.result.unique is True
            and outcome.witness is not None
            and problem.test_cases
            and next(iter(outcome.witness.values())) == problem.test_cases[0].expected_output
        ):
            passed += 1
    return passed, len(problems)


async def audit_mutations(
    problems: list[VerifiedProblem],
) -> tuple[float, int, int]:
    """Run mutation audits; returns (kill_rate, killed, total)."""
    mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
    reports = await mutator.audit_many(problems)
    total = sum(report.total_mutants for report in reports)
    killed = sum(report.killed for report in reports)
    rate = (killed / total) if total else 1.0
    return rate, killed, total


def summarize(problems: list[VerifiedProblem]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for problem in problems:
        counter[f"{problem.spec.domain}/{problem.spec.difficulty.value}"] += 1
    return counter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_benchmark",
        description=f"Build the curated {RELEASE_NAME} standard benchmark release.",
    )
    parser.add_argument(
        "--samples-per-domain",
        type=int,
        default=100,
        help="Problems per domain, split evenly across the four difficulty tiers.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(RELEASE_NAME))
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--skip-mutation-audit", action="store_true")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload the release to the Hugging Face Hub after validation gates pass.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="",
        help="Hub dataset repo id for --publish (e.g. 'user/proceval-v1-0').",
    )
    parser.add_argument("--private", action="store_true", help="Create the Hub repo as private.")
    parser.add_argument(
        "--hf-token", type=str, default=None, help="Hub token (defaults to $HF_TOKEN)."
    )
    args = parser.parse_args(argv)
    if args.publish and not args.repo_id:
        parser.error("--repo-id is required when --publish is set")

    output_dir = args.output_dir.expanduser()
    console.rule(f"[bold cyan]{RELEASE_NAME} builder")

    problems = generate_problems(args.samples_per_domain, args.seed)
    distribution = summarize(problems)
    table = Table(title="Generated Distribution", header_style="bold cyan")
    table.add_column("Domain / Tier")
    table.add_column("Count", justify="right")
    for key in sorted(distribution):
        table.add_row(key, str(distribution[key]))
    console.print(table)

    console.print("[bold]Gate 1:[/bold] re-verifying Z3 satisfiability + uniqueness...")
    unique_ok, unique_total = verify_uniqueness(problems, Z3Verifier.DEFAULT_TIMEOUT_MS)

    if args.skip_mutation_audit:
        kill_rate, killed, total_mutants = 1.0, 0, 0
        console.print("[bold yellow]Gate 2 skipped[/bold yellow] (--skip-mutation-audit).")
    else:
        console.print("[bold]Gate 2:[/bold] running AST mutation audits...")
        kill_rate, killed, total_mutants = asyncio.run(audit_mutations(problems))

    validation_table = Table(title="Release Validation Gates", header_style="bold cyan")
    validation_table.add_column("Gate")
    validation_table.add_column("Result")
    validation_table.add_row(
        "Z3 proven unique",
        f"[green]{unique_ok}/{unique_total}[/green]"
        if unique_ok == unique_total
        else f"[red]{unique_ok}/{unique_total}[/red]",
    )
    validation_table.add_row(
        "Mutation kill score",
        f"[green]{kill_rate:.1%} ({killed}/{total_mutants})[/green]"
        if kill_rate == 1.0
        else f"[red]{kill_rate:.1%} ({killed}/{total_mutants})[/red]",
    )
    console.print(validation_table)

    gates_passed = unique_ok == unique_total == len(problems) and kill_rate == 1.0
    if not gates_passed:
        console.print("[bold red]Validation gates failed; aborting release.[/bold red]")
        return 1

    batch = make_batch(
        domain="multi",
        generator_name=RELEASE_NAME,
        problems=problems,
        batch_id=RELEASE_NAME.replace(".", "-"),
    )
    jsonl_path = export_batch(batch, output_dir / "benchmark.jsonl")
    parquet_path = export_hf_parquet(problems, output_dir / "hf")

    manifest = {
        "name": RELEASE_NAME,
        "created_at": datetime.now(UTC).isoformat(),
        "base_seed": args.seed,
        "num_problems": len(problems),
        "distribution": dict(sorted(distribution.items())),
        "validation": {
            "z3_unique": f"{unique_ok}/{unique_total}",
            "mutation_kill_rate": kill_rate,
            "mutation_killed": killed,
            "mutation_total": total_mutants,
        },
        "artifacts": {"jsonl": str(jsonl_path), "parquet": str(parquet_path)},
        "generator_version": "proceval/0.1.0",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.publish:
        from src.exporters.hf_publisher import HfPublishError, publish_dataset

        try:
            with console.status(f"Publishing to {args.repo_id}..."):
                hub_url = publish_dataset(
                    problems,
                    repo_id=args.repo_id,
                    private=args.private,
                    token=args.hf_token,
                    dataset_name=RELEASE_NAME,
                    base_seed=args.seed,
                )
        except HfPublishError as exc:
            console.print(f"[bold red]Hub publish failed:[/bold red] {exc}")
            return 1
        manifest["hub_url"] = hub_url
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        console.print(f"[bold green]Published:[/bold green] {hub_url}")

    console.print(
        f"[bold green]Release ready:[/bold green] {len(problems)} problems -> "
        f"{jsonl_path}, {parquet_path}, {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
