#!/usr/bin/env python3
"""Release helper: verify artifact integrity, then publish to the HF Hub.

Checks that ``artifacts/proceval_v1.jsonl`` and ``artifacts/manifest.json``
are present and internally consistent (SHA-256 hashes, row counts, domain and
difficulty distributions, and per-row verification evidence). When ``HF_TOKEN``
is present in the environment, publishes via ``proceval push-hf``; otherwise
the publish step is skipped with a warning (exit code stays 0).

Usage:
    python scripts/publish_release.py [--artifacts-dir artifacts]
        [--repo-id user/proceval-v1] [--private] [--dry-run]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

console = Console()


def verify_artifacts(artifacts_dir: Path) -> tuple[list[str], dict[str, object]]:
    """Run all integrity checks; returns (issues, manifest)."""
    issues: list[str] = []
    jsonl_path = artifacts_dir / "proceval_v1.jsonl"
    manifest_path = artifacts_dir / "manifest.json"

    if not jsonl_path.exists():
        issues.append(f"missing dataset: {jsonl_path}")
        return issues, {}
    if not manifest_path.exists():
        issues.append(f"missing manifest: {manifest_path}")
        return issues, {}

    manifest: dict[str, object] = json.loads(manifest_path.read_text(encoding="utf-8"))

    hashes = manifest.get("artifact_hashes", {})  # type: ignore[union-attr]
    for relative, expected in hashes.items():  # type: ignore[union-attr]
        artifact = artifacts_dir / relative
        if not artifact.exists():
            issues.append(f"manifest references missing artifact: {relative}")
            continue
        actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if actual != expected:
            issues.append(
                f"sha256 mismatch for {relative}: manifest={expected[:12]}.. actual={actual[:12]}.."
            )

    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_rows = manifest.get("num_problems")
    if expected_rows is not None and len(rows) != expected_rows:
        issues.append(f"row count {len(rows)} != manifest num_problems {expected_rows}")

    def _lacks_evidence(row: dict) -> bool:
        verification = row.get("verification", {})
        return verification.get("status") != "sat" or verification.get("unique") is not True

    unverified = [row.get("spec", {}).get("id", "?") for row in rows if _lacks_evidence(row)]
    if unverified:
        issues.append(f"{len(unverified)} row(s) lack sat/unique verification evidence")

    domain_counts = manifest.get("domain_counts", {})  # type: ignore[union-attr]
    actual_domains = Counter(row.get("spec", {}).get("domain") for row in rows)
    for domain, expected_count in domain_counts.items():  # type: ignore[union-attr]
        if actual_domains.get(domain, 0) != expected_count:
            issues.append(
                f"domain {domain}: {actual_domains.get(domain, 0)} rows "
                f"!= manifest {expected_count}"
            )

    difficulty_counts = manifest.get("difficulty_counts", {})  # type: ignore[union-attr]
    actual_difficulties = Counter(row.get("spec", {}).get("difficulty") for row in rows)
    for difficulty, expected_count in difficulty_counts.items():  # type: ignore[union-attr]
        if actual_difficulties.get(difficulty, 0) != expected_count:
            issues.append(
                f"difficulty {difficulty}: {actual_difficulties.get(difficulty, 0)} rows "
                f"!= manifest {expected_count}"
            )

    return issues, manifest


def build_push_command(jsonl_path: Path, repo_id: str, *, private: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "src.cli",
        "push-hf",
        str(jsonl_path),
        "--repo-id",
        repo_id,
    ]
    if private:
        command.append("--private")
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="publish_release",
        description="Verify release artifacts and publish them to the Hugging Face Hub.",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--repo-id", type=str, default="", help="Hub dataset repo id (required when publishing)."
    )
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run integrity checks and print the push command without uploading.",
    )
    args = parser.parse_args(argv)

    artifacts_dir = args.artifacts_dir.expanduser()
    console.rule("[bold cyan]proceval release helper")

    issues, manifest = verify_artifacts(artifacts_dir)
    check_table = Table(title="Artifact integrity", header_style="bold cyan")
    check_table.add_column("Check")
    check_table.add_column("Result")
    jsonl_path = artifacts_dir / "proceval_v1.jsonl"
    check_table.add_row(
        "Dataset present", "[green]yes[/green]" if jsonl_path.exists() else "[red]no[/red]"
    )
    check_table.add_row(
        "Manifest present",
        "[green]yes[/green]" if (artifacts_dir / "manifest.json").exists() else "[red]no[/red]",
    )
    check_table.add_row(
        "Rows verified (sat/unique)",
        "[green]all[/green]" if not any("lack" in i for i in issues) else "[red]some[/red]",
    )
    check_table.add_row(
        "Hashes & counts",
        "[green]match[/green]"
        if not any("mismatch" in i or "!= manifest" in i for i in issues)
        else "[red]mismatch[/red]",
    )
    console.print(check_table)

    if issues:
        for issue in issues:
            console.print(f"[red]INTEGRITY:[/red] {issue}")
        console.print("[bold red]Integrity checks failed; refusing to publish.[/bold red]")
        return 1
    console.print(
        f"[green]Integrity OK:[/green] {manifest.get('num_problems')} problems, "
        f"kill rate {manifest.get('verification', {}).get('mutation_kill_rate')}"  # type: ignore[union-attr]
    )

    token = os.environ.get("HF_TOKEN", "")
    if not token:
        console.print(
            "[yellow]HF_TOKEN not set; skipping Hub publish.[/yellow] "
            "Set HF_TOKEN (and pass --repo-id) to publish."
        )
        return 0

    if not args.repo_id:
        console.print("[red]--repo-id is required when HF_TOKEN is set.[/red]")
        return 2

    command = build_push_command(jsonl_path, args.repo_id, private=args.private)
    if args.dry_run:
        console.print(f"[bold]dry-run:[/bold] would run: {' '.join(command)}")
        return 0

    console.print(f"[bold]Publishing to[/bold] {args.repo_id}...")
    result = subprocess.run(command)
    if result.returncode != 0:
        console.print("[bold red]push-hf failed.[/bold red]")
        return result.returncode
    console.print("[bold green]Published.[/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
