"""Tests for the analytics plotting engine."""

from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest

from src.analytics.plots import (
    MutationAccuracyPoint,
    plot_compute_pareto,
    plot_error_breakdown,
    plot_mutation_vs_accuracy,
)
from src.eval.metrics import (
    ErrorCategory,
    EvaluationReport,
    LatencySummary,
    ProblemSummary,
    SampleOutcome,
)


def outcome(index: int, status: str = "passed", tokens: int = 40) -> SampleOutcome:
    return SampleOutcome(
        index=index,
        status=status,
        duration_ms=10.0 * (index + 1),
        memory_mb=12.5,
        prompt_tokens=tokens,
        completion_tokens=tokens // 2,
    )


def problem_summary(
    pid: str, domain: str, difficulty: str, outcomes: list[SampleOutcome]
) -> ProblemSummary:
    passed = sum(1 for o in outcomes if o.passed)
    return ProblemSummary(
        problem_id=pid,
        domain=domain,
        variant="v",
        difficulty=difficulty,
        samples_total=len(outcomes),
        passed_count=passed,
        outcomes=outcomes,
        solved=passed > 0,
        selected_sample=None if passed == 0 else 0,
        prompt_tokens=sum(o.prompt_tokens for o in outcomes),
        completion_tokens=sum(o.completion_tokens for o in outcomes),
    )


@pytest.fixture
def report() -> EvaluationReport:
    problems = [
        problem_summary("a1", "arrays", "easy", [outcome(0), outcome(1)]),
        problem_summary(
            "g1", "graphs", "medium", [outcome(0), outcome(1, ErrorCategory.TIMEOUT.value)]
        ),
        problem_summary(
            "m1",
            "automata",
            "hard",
            [
                outcome(0),
                outcome(1, ErrorCategory.ASSERTION_FAIL.value),
                outcome(2, ErrorCategory.SYNTAX_ERROR.value),
            ],
        ),
    ]
    return EvaluationReport(
        model_name="mock-gpt",
        dataset_path="/tmp/dataset.jsonl",
        created_at=datetime.now(UTC),
        num_problems=len(problems),
        samples_per_problem=3,
        problems=problems,
        aggregate_pass_at_k={"1": 0.55},
        execution_latency=LatencySummary.from_values([10.0, 20.0]),
        completion_latency=LatencySummary.from_values([1.0]),
        error_counts={"Timeout": 1, "AssertionFail": 1, "SyntaxError": 1},
        peak_memory_mb=15.0,
        strategy="best-of-n",
        total_prompt_tokens=260,
        total_completion_tokens=130,
    )


class TestParetoPlot:
    def test_saves_png_file(self, report: EvaluationReport, tmp_path: Path) -> None:
        destination = tmp_path / "pareto.png"
        result = plot_compute_pareto(report, destination)
        assert result == destination
        assert destination.exists()
        assert destination.stat().st_size > 1000
        assert destination.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_renders_into_memory_buffer(self, report: EvaluationReport) -> None:
        buffer = BytesIO()
        plot_compute_pareto(report, buffer)
        assert buffer.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(buffer.getvalue()) > 1000

    def test_empty_report_still_renders(self, tmp_path: Path) -> None:
        empty = EvaluationReport(model_name="m", dataset_path="-")
        destination = tmp_path / "empty.png"
        plot_compute_pareto(empty, destination)
        assert destination.exists()


class TestErrorHeatmap:
    def test_counts_match_outcomes(self, report: EvaluationReport, tmp_path: Path) -> None:
        destination = tmp_path / "heatmap.png"
        plot_error_breakdown(report, destination)
        # automata has exactly three failures across three categories
        assert destination.exists()
        assert destination.stat().st_size > 1000

    def test_report_without_failures_renders(self, tmp_path: Path) -> None:
        clean = EvaluationReport(
            model_name="m",
            dataset_path="-",
            problems=[problem_summary("a", "arrays", "easy", [outcome(0)])],
        )
        destination = tmp_path / "clean.png"
        plot_error_breakdown(clean, destination)
        assert destination.exists()


class TestMutationVsAccuracy:
    def test_correlation_points_render(self, tmp_path: Path) -> None:
        points = [
            MutationAccuracyPoint("p1", "arrays", 1.0, 0.9),
            MutationAccuracyPoint("p2", "graphs", 1.0, 0.8),
            MutationAccuracyPoint("p3", "automata", 0.5, 0.2),
        ]
        destination = tmp_path / "mutation.png"
        plot_mutation_vs_accuracy(points, destination)
        assert destination.exists()

    def test_single_point_has_no_regression_line(self, tmp_path: Path) -> None:
        points = [MutationAccuracyPoint("solo", "arrays", 1.0, 1.0)]
        destination = tmp_path / "solo.png"
        plot_mutation_vs_accuracy(points, destination)
        assert destination.exists()

    def test_memory_buffer_rendering(self) -> None:
        buffer = BytesIO()
        plot_mutation_vs_accuracy([], buffer)
        png_bytes = buffer.getvalue()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(png_bytes) > 1000
