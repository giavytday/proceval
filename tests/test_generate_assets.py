"""Tests for the documentation asset generator script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_assets.py"


class TestGenerateAssets:
    def test_renders_all_three_figures(self, tmp_path: Path) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--output-dir",
                str(tmp_path),
                "--samples",
                "1",
                "--per-tier",
                "1",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

        expected = (
            "pareto_scaling.png",
            "mutation_kill_rate.png",
            "domain_breakdown.png",
        )
        for name in expected:
            figure = tmp_path / name
            assert figure.exists(), f"missing {name}"
            assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert figure.stat().st_size > 5000
