"""Tests for the multi-model frontier runner script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_frontier_evals.py"

from src.exporters.jsonl import export_batch, make_batch  # noqa: E402
from src.generators.array_invariants import ArrayInvariantsGenerator  # noqa: E402
from src.generators.graph_invariants import GraphInvariantsGenerator  # noqa: E402
from src.generators.state_machine import StateMachineGenerator  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    problems = (
        [
            ArrayInvariantsGenerator(difficulty=tier).generate(10_000 + index)
            for tier in ("easy", "medium")
            for index in range(2)
        ]
        + [
            GraphInvariantsGenerator(difficulty=tier, variants=["dag_reachability"]).generate(
                20_000 + index
            )
            for tier in ("easy", "medium")
            for index in range(2)
        ]
        + [
            StateMachineGenerator(difficulty=tier, variants=["dfa_string_acceptance"]).generate(
                30_000 + index
            )
            for tier in ("easy", "medium")
            for index in range(2)
        ]
    )
    dataset_path = tmp_path_factory.mktemp("data") / "mini.jsonl"
    export_batch(
        make_batch(domain="multi", generator_name="test", problems=problems, batch_id="mini"),
        dataset_path,
    )
    return dataset_path


def run_frontier(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )


class TestFrontierRunner:
    def test_single_mock_model_end_to_end(self, dataset: Path, tmp_path: Path) -> None:
        result = run_frontier(
            [
                "--models",
                "mock-gpt",
                "--dataset",
                str(dataset),
                "--output-dir",
                str(tmp_path),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--leaderboard",
                str(tmp_path / "LEADERBOARD.md"),
                "--samples",
                "2",
            ]
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

        aggregate = json.loads((tmp_path / "multi_model_results.json").read_text())
        assert aggregate["samples"] == 2
        assert len(aggregate["models"]) == 1
        entry = aggregate["models"][0]
        assert entry["model"] == "mock-gpt"
        assert entry["mode"] == "mock"
        assert entry["pass_at_k"]["1"] == 1.0
        assert set(entry["accuracy_by_domain"]) == {"arrays", "graphs", "automata"}
        assert entry["avg_tokens_per_problem"] > 0

        figure = tmp_path / "figs" / "multi_model_pareto.png"
        assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        leaderboard = (tmp_path / "LEADERBOARD.md").read_text()
        assert (
            "| Model | Array Acc | DAG Acc | DFA Acc | Pass@1 | Pass@5 | Avg Token Cost |"
            in leaderboard
        )
        assert "mock-gpt (mock)" in leaderboard
        assert "100.0%" in leaderboard
        assert "n/a" in leaderboard  # Pass@5 with only 2 samples

    def test_multiple_models_overlay(self, dataset: Path, tmp_path: Path) -> None:
        result = run_frontier(
            [
                "--models",
                "mock-gpt,mock-claude",
                "--dataset",
                str(dataset),
                "--output-dir",
                str(tmp_path),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--leaderboard",
                str(tmp_path / "LEADERBOARD.md"),
                "--samples",
                "1",
            ]
        )
        assert result.returncode == 0, result.stderr
        aggregate = json.loads((tmp_path / "multi_model_results.json").read_text())
        assert [m["model"] for m in aggregate["models"]] == ["mock-gpt", "mock-claude"]

        leaderboard = (tmp_path / "LEADERBOARD.md").read_text()
        assert leaderboard.count("\n| mock-") == 2

    def test_live_model_without_key_falls_back_to_mock(
        self, dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        result = run_frontier(
            [
                "--models",
                "gpt-4o-mini",
                "--dataset",
                str(dataset),
                "--output-dir",
                str(tmp_path),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--leaderboard",
                str(tmp_path / "LEADERBOARD.md"),
                "--samples",
                "1",
            ]
        )
        assert result.returncode == 0, result.stderr
        entry = json.loads((tmp_path / "multi_model_results.json").read_text())["models"][0]
        assert entry["model"] == "gpt-4o-mini"
        assert entry["mode"] == "mock"  # graceful fallback

    def test_missing_dataset_fails_cleanly(self, tmp_path: Path) -> None:
        result = run_frontier(
            [
                "--models",
                "mock-gpt",
                "--dataset",
                str(tmp_path / "nope.jsonl"),
                "--output-dir",
                str(tmp_path),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--leaderboard",
                str(tmp_path / "LEADERBOARD.md"),
            ]
        )
        assert result.returncode == 1
        assert "Dataset not found" in result.stdout

    def test_empty_models_rejected(self, tmp_path: Path) -> None:
        result = run_frontier(
            [
                "--models",
                " , ,",
                "--dataset",
                str(dataset),
                "--output-dir",
                str(tmp_path),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--leaderboard",
                str(tmp_path / "LEADERBOARD.md"),
            ]
        )
        assert result.returncode == 2


class TestLeaderboardRendering:
    def test_render_includes_all_columns_and_modes(self) -> None:
        from scripts.run_frontier_evals import render_leaderboard_md

        rows = [
            {
                "model": "mock-gpt",
                "mode": "mock",
                "accuracy_by_domain": {"arrays": 1.0, "graphs": 0.5, "automata": 0.0},
                "pass_at_k": {"1": 0.5, "5": 0.9},
                "avg_tokens_per_problem": 4321,
            }
        ]
        rendered = render_leaderboard_md(rows, samples=5)
        assert (
            "| Model | Array Acc | DAG Acc | DFA Acc | Pass@1 | Pass@5 | Avg Token Cost |"
            in rendered
        )
        assert "mock-gpt (mock) | 100.0% | 50.0% | 0.0% | 50.0% | 90.0% | 4,321 tok |" in rendered

    def test_render_pass5_na_when_underfive_samples(self) -> None:
        from scripts.run_frontier_evals import render_leaderboard_md

        rows = [
            {
                "model": "m",
                "mode": "live",
                "accuracy_by_domain": {},
                "pass_at_k": {"1": 1.0},
                "avg_tokens_per_problem": 10,
            }
        ]
        assert "n/a" in render_leaderboard_md(rows, samples=3)
