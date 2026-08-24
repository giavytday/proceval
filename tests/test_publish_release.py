"""Tests for the release helper script (integrity checks + gated publishing)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "publish_release.py"


def write_release(tmp_path: Path) -> Path:
    """Produce a real (quick) release for integrity testing."""
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_official_v1.py"),
            "--quick",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    return tmp_path


def run_helper(
    args: list[str], env_overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    import os

    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    env.update(env_overrides or {})
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


class TestIntegrityChecks:
    def test_valid_release_passes(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        result = run_helper(["--artifacts-dir", str(tmp_path), "--dry-run"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Integrity OK" in result.stdout

    def test_tampered_dataset_fails_hash_check(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        jsonl_path = tmp_path / "proceval_v1.jsonl"
        jsonl_path.write_text(jsonl_path.read_text() + jsonl_path.read_text())
        result = run_helper(["--artifacts-dir", str(tmp_path)])
        assert result.returncode == 1
        assert "sha256 mismatch" in result.stdout

    def test_missing_manifest_fails(self, tmp_path: Path) -> None:
        (tmp_path / "proceval_v1.jsonl").write_text("{}\n")
        result = run_helper(["--artifacts-dir", str(tmp_path)])
        assert result.returncode == 1
        assert "missing manifest" in result.stdout

    def test_stripped_verification_evidence_fails(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        jsonl_path = tmp_path / "proceval_v1.jsonl"
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line]
        for row in rows:
            row["verification"]["unique"] = False
        jsonl_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        result = run_helper(["--artifacts-dir", str(tmp_path)])
        assert result.returncode == 1
        assert "verification evidence" in result.stdout


class TestPublishGating:
    def test_skips_gracefully_without_hf_token(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        result = run_helper(["--artifacts-dir", str(tmp_path)])
        assert result.returncode == 0
        assert "HF_TOKEN not set" in result.stdout

    def test_token_without_repo_id_errors(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        result = run_helper(["--artifacts-dir", str(tmp_path)], env_overrides={"HF_TOKEN": "hf_x"})
        assert result.returncode == 2
        assert "--repo-id is required" in result.stdout

    def test_dry_run_prints_command_without_uploading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_dummy")
        write_release(tmp_path)
        result = run_helper(
            [
                "--artifacts-dir",
                str(tmp_path),
                "--repo-id",
                "user/test-release",
                "--dry-run",
            ],
            env_overrides={"HF_TOKEN": "hf_dummy"},
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "dry-run:" in result.stdout
        assert "push-hf" in result.stdout
        assert "user/test-release" in result.stdout
        assert "--private" not in result.stdout.split("dry-run:")[1]

    def test_dry_run_private_flag_propagates(self, tmp_path: Path) -> None:
        write_release(tmp_path)
        result = run_helper(
            [
                "--artifacts-dir",
                str(tmp_path),
                "--repo-id",
                "user/test-release",
                "--private",
                "--dry-run",
            ],
            env_overrides={"HF_TOKEN": "hf_dummy"},
        )
        assert result.returncode == 0
        assert "--private" in result.stdout.split("dry-run:")[1]
