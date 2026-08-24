"""Tests for the curated benchmark release script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_benchmark.py"


def run_builder(output_dir: Path, samples_per_domain: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--samples-per-domain",
            str(samples_per_domain),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )


class TestBuildBenchmarkScript:
    def test_small_release_builds_and_validates(self, tmp_path: Path) -> None:
        result = run_builder(tmp_path / "sample_benchmark", 3)
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

        output = tmp_path / "sample_benchmark"
        manifest_path = output / "manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["name"] == "proceval-v1.0"
        # 3 domains x (1 easy + 1 medium + 1 hard + 0 extreme)
        assert manifest["num_problems"] == 9

        distribution: dict[str, int] = manifest["distribution"]
        assert sum(distribution.values()) == 9
        for domain in ("arrays", "graphs", "automata"):
            domain_keys = [key for key in distribution if key.startswith(f"{domain}/")]
            assert sum(distribution[key] for key in domain_keys) == 3

        assert manifest["validation"]["z3_unique"] == "9/9"
        assert manifest["validation"]["mutation_kill_rate"] == 1.0

    def test_artifacts_written(self, tmp_path: Path) -> None:
        pytest.importorskip("pandas")
        output = tmp_path / "artifacts"
        result = run_builder(output, 2)
        assert result.returncode == 0, result.stderr

        jsonl_path = output / "benchmark.jsonl"
        rows = [line for line in jsonl_path.read_text().splitlines() if line.strip()]
        assert len(rows) == 6
        for row in rows:
            record = json.loads(row)
            assert record["verification"]["unique"] is True
            assert record["spec"]["difficulty"] in {"easy", "medium", "hard", "extreme"}
        parquet_path = output / "hf" / "train-00000-of-00001.parquet"
        assert parquet_path.exists()

    def test_generated_dataset_loads_via_exporter(self, tmp_path: Path) -> None:
        from src.exporters.jsonl import load_dataset

        output = tmp_path / "reload"
        assert run_builder(output, 1).returncode == 0
        problems = load_dataset(output / "benchmark.jsonl")
        assert len(problems) == 3
        assert {p.spec.domain for p in problems} == {"arrays", "graphs", "automata"}
