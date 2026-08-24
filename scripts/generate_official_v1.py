#!/usr/bin/env python3
"""Build the official ``proceval_v1`` benchmark release.

Exports ``artifacts/proceval_v1.jsonl`` (default: 300 problems -- 100 arrays,
100 graphs, 100 automata split evenly across easy/medium/hard/extreme) plus a
``artifacts/manifest.json`` containing domain distributions, estimated prompt
token footprints, SHA-256 artifact hashes, and full verification results.

Usage:
    python scripts/generate_official_v1.py [--samples-per-domain 100]
        [--output-dir artifacts] [--quick] [--seed N] [--skip-audit]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import asyncio  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import UTC, datetime  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.progress import Progress  # noqa: E402
from rich.table import Table  # noqa: E402

from src.core.mutator import AstMutator  # noqa: E402
from src.core.sandbox import SandboxLimits  # noqa: E402
from src.core.schema import DifficultyLevel, VerifiedProblem  # noqa: E402
from src.core.verifier import Z3Verifier  # noqa: E402
from src.eval.client import estimate_tokens  # noqa: E402
from src.eval.runner import build_prompt  # noqa: E402
from src.exporters.hf_dataset import export_hf_parquet  # noqa: E402
from src.exporters.jsonl import export_batch, make_batch  # noqa: E402
from src.generators.base import GenerationError  # noqa: E402

console = Console()

DOMAINS: tuple[str, ...] = ("arrays", "graphs", "automata")
RELEASE_NAME = "proceval_v1"
TIERS = list(DifficultyLevel)


def _distribute(total: int, buckets: int) -> list[int]:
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
    return {
        domain: {tier: generator_cls(difficulty=tier) for tier in TIERS}
        for domain, generator_cls in factory.items()
    }


def generate_problems(samples_per_domain: int, base_seed: int) -> list[VerifiedProblem]:
    generators = _build_generators()
    per_tier = _distribute(samples_per_domain, len(TIERS))
    problems: list[VerifiedProblem] = []
    seen_ids: set[str] = set()
    seed_counter = iter(range(base_seed, base_seed + 10_000_000))
    total = sum(per_tier) * len(DOMAINS)

    with Progress(console=console) as progress:
        task = progress.add_task("Synthesizing verified problems...", total=total)
        for domain in DOMAINS:
            for tier, quota in zip(TIERS, per_tier, strict=True):
                emitted = 0
                attempts = 0
                max_attempts = max(quota * 25, 60)
                while emitted < quota and attempts < max_attempts:
                    attempts += 1
                    seed = next(seed_counter)
                    try:
                        problem = generators[domain][tier].generate(seed)  # type: ignore[attr-defined]
                    except GenerationError:
                        continue
                    if problem.spec.id in seen_ids:
                        continue
                    seen_ids.add(problem.spec.id)
                    problems.append(problem)
                    emitted += 1
                    progress.advance(task)
    return problems


def verify_uniqueness(problems: list[VerifiedProblem]) -> tuple[int, int]:
    from src.generators.array_invariants import rebuild_constraints as rebuild_arrays
    from src.generators.graph_invariants import rebuild_constraints as rebuild_graphs
    from src.generators.state_machine import rebuild_constraints as rebuild_automata

    rebuilder = {
        "arrays": rebuild_arrays,
        "graphs": rebuild_graphs,
        "automata": rebuild_automata,
    }
    verifier = Z3Verifier(timeout_ms=Z3Verifier.DEFAULT_TIMEOUT_MS)
    passed = 0
    with Progress(console=console) as progress:
        task = progress.add_task("Re-proving Z3 uniqueness...", total=len(problems))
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
            progress.advance(task)
    return passed, len(problems)


def audit_mutations(problems: list[VerifiedProblem]) -> tuple[float, int, int, int]:
    mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
    reports = asyncio.run(mutator.audit_many(problems))
    total = sum(report.total_mutants for report in reports)
    killed = sum(report.killed for report in reports)
    survivor_problems = sum(1 for report in reports if not report.fully_killed)
    rate = (killed / total) if total else 1.0
    return rate, killed, total, survivor_problems


def token_footprint(problems: list[VerifiedProblem]) -> dict[str, int]:
    per_domain: Counter[str] = Counter()
    for problem in problems:
        per_domain[problem.spec.domain] += estimate_tokens(build_prompt(problem))
    per_domain["total"] = sum(per_domain.values())
    return dict(per_domain)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_official_v1",
        description=f"Build the official {RELEASE_NAME} benchmark release.",
    )
    parser.add_argument(
        "--samples-per-domain",
        type=int,
        default=100,
        help="Problems per domain, split evenly across the four tiers (default: 100).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Shorthand for --samples-per-domain 3 (fast smoke of the full pipeline).",
    )
    args = parser.parse_args(argv)
    if args.quick:
        args.samples_per_domain = 3

    output_dir = args.output_dir.expanduser()
    console.rule(f"[bold cyan]{RELEASE_NAME} builder")

    problems = generate_problems(args.samples_per_domain, args.seed)

    domain_counts: Counter[str] = Counter(p.spec.domain for p in problems)
    difficulty_counts: Counter[str] = Counter(p.spec.difficulty.value for p in problems)
    distribution: Counter[str] = Counter(
        f"{p.spec.domain}/{p.spec.difficulty.value}" for p in problems
    )

    dist_table = Table(title="Distribution", header_style="bold cyan")
    dist_table.add_column("Slice")
    dist_table.add_column("Count", justify="right")
    for key in sorted(distribution):
        dist_table.add_row(key, str(distribution[key]))
    console.print(dist_table)

    console.print("[bold]Verification gate 1:[/bold] Z3 uniqueness for every instance...")
    unique_ok, unique_total = verify_uniqueness(problems)

    if args.skip_audit:
        kill_rate, killed, total_mutants, survivor_problems = 1.0, 0, 0, 0
        console.print("[bold yellow]Mutation audit skipped[/bold yellow] (--skip-audit).")
    else:
        console.print("[bold]Verification gate 2:[/bold] AST mutation audits...")
        kill_rate, killed, total_mutants, survivor_problems = audit_mutations(problems)

    gates_table = Table(title="Verification Results", header_style="bold cyan")
    gates_table.add_column("Check")
    gates_table.add_column("Result")
    gates_table.add_row(
        "Zero unverified items",
        f"[green]{unique_ok}/{unique_total}[/green]"
        if unique_ok == unique_total
        else f"[red]{unique_ok}/{unique_total}[/red]",
    )
    gates_table.add_row(
        "Mutation kill rate",
        f"[green]{kill_rate:.1%} ({killed}/{total_mutants})[/green]"
        if kill_rate == 1.0
        else f"[red]{kill_rate:.1%} ({killed}/{total_mutants}, {survivor_problems} problems)[/red]",
    )
    console.print(gates_table)

    if unique_ok != unique_total or kill_rate != 1.0:
        console.print("[bold red]Verification failed; refusing to write artifacts.[/bold red]")
        return 1

    batch = make_batch(
        domain="multi",
        generator_name=RELEASE_NAME,
        problems=problems,
        batch_id=RELEASE_NAME,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = export_batch(batch, output_dir / "proceval_v1.jsonl")
    parquet_path = export_hf_parquet(problems, output_dir / "hf")

    manifest = {
        "name": RELEASE_NAME,
        "created_at": datetime.now(UTC).isoformat(),
        "base_seed": args.seed,
        "num_problems": len(problems),
        "domain_counts": dict(sorted(domain_counts.items())),
        "difficulty_counts": {k: difficulty_counts[k] for k in TIERS if difficulty_counts[k]},
        "distribution": dict(sorted(distribution.items())),
        "prompt_token_footprint": token_footprint(problems),
        "verification": {
            "z3_unique": f"{unique_ok}/{unique_total}",
            "unverified_items": unique_total - unique_ok,
            "mutation_kill_rate": kill_rate,
            "mutation_killed": killed,
            "mutation_total": total_mutants,
            "problems_with_survivors": survivor_problems,
        },
        "artifact_hashes": {
            "proceval_v1.jsonl": sha256_of(jsonl_path),
            "hf/train-00000-of-00001.parquet": sha256_of(parquet_path),
        },
        "artifact_sizes_bytes": {
            "proceval_v1.jsonl": jsonl_path.stat().st_size,
            "hf/train-00000-of-00001.parquet": parquet_path.stat().st_size,
        },
        "generator_version": "proceval/0.1.0",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    console.print(
        f"[bold green]Release complete:[/bold green] {len(problems)} problems -> "
        f"{jsonl_path} (+ {parquet_path}, {manifest_path})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
