"""Tests for the Streamlit dashboard helper functions."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.core.mutator import MutationKind
from src.eval.metrics import (
    ErrorCategory,
    EvaluationReport,
    ProblemSummary,
    SampleOutcome,
)
from src.generators.array_invariants import ArrayInvariantsGenerator
from src.ui.app import (
    constraint_rows,
    error_matrix,
    leaderboard_rows,
    load_problems,
    load_report,
    mutant_diffs,
    passk_rows,
    problem_options,
)
from src.ui.app import test_case_preview as case_preview


@pytest.fixture(scope="module")
def problem() -> object:
    return ArrayInvariantsGenerator(difficulty="easy", variants=["equilibrium_index"]).generate(11)


@pytest.fixture
def report() -> EvaluationReport:
    outcomes = [
        SampleOutcome(index=0, status="passed", prompt_tokens=40, completion_tokens=20),
        SampleOutcome(
            index=1, status=ErrorCategory.TIMEOUT.value, prompt_tokens=40, completion_tokens=20
        ),
    ]
    summary = ProblemSummary(
        problem_id="p1",
        domain="arrays",
        variant="v",
        difficulty="easy",
        samples_total=2,
        passed_count=1,
        outcomes=outcomes,
        prompt_tokens=80,
        completion_tokens=40,
    )
    return EvaluationReport(
        model_name="mock-gpt",
        dataset_path="d.jsonl",
        created_at=datetime.now(UTC),
        num_problems=1,
        samples_per_problem=2,
        problems=[summary],
        aggregate_pass_at_k={"1": 0.5, "2": 0.75},
    )


class TestProblemHelpers:
    def test_problem_options_labels(self, problem: object) -> None:
        labels = problem_options([problem])  # type: ignore[list-item]
        assert len(labels) == 1
        assert "arrays-equilibrium_index" in labels[0]
        assert "[easy]" in labels[0]

    def test_constraint_rows_flatten_spec(self, problem: object) -> None:
        rows = constraint_rows(problem)  # type: ignore[arg-type]
        names = {row["name"] for row in rows}
        assert {"value_bounds", "solution_existence", "solution_uniqueness"} <= names
        assert all(set(row) == {"name", "expression", "description"} for row in rows)

    def test_case_preview_is_valid_json(self, problem: object) -> None:
        preview = case_preview(problem)  # type: ignore[arg-type]
        payload = json.loads(preview)
        assert "array" in payload["input"]
        assert isinstance(payload["expected_output"], int)
        assert preview  # non-empty serialization

    def test_load_problems_and_report_round_trip(
        self, problem: object, report: EvaluationReport, tmp_path: Path
    ) -> None:
        from src.exporters.jsonl import export_batch, make_batch

        dataset_path = export_batch(
            make_batch(domain="arrays", generator_name="g", problems=[problem], batch_id="b"),  # type: ignore[list-item]
            tmp_path / "d.jsonl",
        )
        results_path = tmp_path / "r.json"
        results_path.write_text(report.model_dump_json())

        loaded = load_problems(dataset_path)
        assert loaded[0].spec.id == problem.spec.id  # type: ignore[union-attr]
        assert load_report(results_path).model_name == "mock-gpt"


class TestMutationInspectorHelpers:
    def test_mutant_diffs_contain_unified_diffs(self, problem: object) -> None:
        diffs = mutant_diffs(problem)  # type: ignore[arg-type]
        assert len(diffs) >= 1
        for entry in diffs:
            assert entry["kind"] in {kind.value for kind in MutationKind}
            assert entry["diff"].startswith("---")
            assert "reference" in entry["diff"]

    def test_mutant_diffs_limit_is_respected(self, problem: object) -> None:
        diffs = mutant_diffs(problem, limit=1)  # type: ignore[arg-type]
        assert len(diffs) == 1


class TestLeaderboardHelpers:
    def test_leaderboard_rows(self, report: EvaluationReport) -> None:
        rows = leaderboard_rows(report)
        assert rows == [
            {
                "problem_id": "p1",
                "domain": "arrays",
                "variant": "v",
                "difficulty": "easy",
                "passed": 1,
                "samples": 2,
                "accuracy": 0.5,
                "solved": None,
                "tokens": 120,
            }
        ]

    def test_error_matrix_counts_by_domain(self, report: EvaluationReport) -> None:
        matrix = error_matrix(report)
        assert matrix == {
            "arrays": {
                "SyntaxError": 0,
                "Timeout": 1,
                "AssertionFail": 0,
                "OOM": 0,
                "RuntimeError": 0,
            }
        }

    def test_passk_rows_sorted_numerically(self, report: EvaluationReport) -> None:
        rows = passk_rows(report)
        assert rows == [
            {"k": 1, "pass_at_k": 0.5},
            {"k": 2, "pass_at_k": 0.75},
        ]

    def test_empty_report_produces_empty_structures(self) -> None:
        empty = EvaluationReport(model_name="m", dataset_path="-")
        assert leaderboard_rows(empty) == []
        assert error_matrix(empty) == {}
        assert passk_rows(empty) == []
