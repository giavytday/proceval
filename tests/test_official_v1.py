"""Tests for the official proceval_v1 release builder script."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_official_v1.py"


def run_builder(
    output_dir: Path, extra: list[str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--output-dir", str(output_dir), *(extra or [])],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )


class TestOfficialV1Builder:
    def test_quick_build_produces_verified_artifacts(self, tmp_path: Path) -> None:
        result = run_builder(tmp_path / "artifacts", ["--quick", "--seed", "77"])
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

        output = tmp_path / "artifacts"
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["name"] == "proceval_v1"
        assert manifest["num_problems"] == 9  # 3 domains x 3 populated tiers

        distribution: dict[str, int] = manifest["distribution"]
        assert sum(distribution.values()) == 9
        for domain in ("arrays", "graphs", "automata"):
            assert sum(v for k, v in distribution.items() if k.startswith(f"{domain}/")) == 3

        verification = manifest["verification"]
        assert verification["z3_unique"] == "9/9"
        assert verification["unverified_items"] == 0
        assert verification["mutation_kill_rate"] == 1.0
        assert verification["problems_with_survivors"] == 0

    def test_manifest_hashes_and_token_footprint(self, tmp_path: Path) -> None:
        pytest.importorskip("pandas")
        output = tmp_path / "artifacts"
        assert run_builder(output, ["--quick"]).returncode == 0

        manifest = json.loads((output / "manifest.json").read_text())
        jsonl_path = output / "proceval_v1.jsonl"
        parquet_path = output / "hf" / "train-00000-of-00001.parquet"
        assert jsonl_path.exists() and parquet_path.exists()

        hashes = manifest["artifact_hashes"]
        assert hashes["proceval_v1.jsonl"] == hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
        assert (
            hashes["hf/train-00000-of-00001.parquet"]
            == hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        )
        sizes = manifest["artifact_sizes_bytes"]
        assert sizes["proceval_v1.jsonl"] == jsonl_path.stat().st_size

        footprint = manifest["prompt_token_footprint"]
        assert set(footprint) == {"arrays", "graphs", "automata", "total"}
        assert footprint["total"] == sum(footprint[d] for d in ("arrays", "graphs", "automata"))
        assert footprint["total"] > 0

    def test_jsonl_rows_are_all_verified(self, tmp_path: Path) -> None:
        output = tmp_path / "artifacts"
        assert run_builder(output, ["--quick"]).returncode == 0
        rows = [
            json.loads(line)
            for line in (output / "proceval_v1.jsonl").read_text().splitlines()
            if line
        ]
        assert len(rows) == 9
        assert all(row["verification"]["status"] == "sat" for row in rows)
        assert all(row["verification"]["unique"] is True for row in rows)
        assert all(row["spec"]["difficulty"] in {"easy", "medium", "hard"} for row in rows)

    def test_quick_flag_overrides_samples(self, tmp_path: Path) -> None:
        result = run_builder(tmp_path / "a", ["--quick", "--samples-per-domain", "500"])
        assert result.returncode == 0
        manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
        assert manifest["num_problems"] == 9  # --quick wins over the flag
