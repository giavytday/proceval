"""Tests for test-time compute scaling: rollouts, repair, and token accounting."""

from __future__ import annotations

import asyncio

import pytest

from src.core.sandbox import SandboxLimits
from src.eval.client import MockModelClient, estimate_tokens
from src.eval.metrics import ErrorCategory
from src.eval.runner import build_prompt
from src.eval.search import SearchRunner, TrajectoryStrategy, build_repair_prompt
from src.generators.array_invariants import ArrayInvariantsGenerator


@pytest.fixture(scope="module")
def problems() -> list:
    generator = ArrayInvariantsGenerator(difficulty="easy", variants=["equilibrium_index"])
    return [generator.generate(seed) for seed in range(3)]


def make_runner(client) -> SearchRunner:
    return SearchRunner(client, limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))


def solutions_for(problems: list) -> dict[str, str]:
    return {problem.spec.id: problem.spec.reference_solution for problem in problems}


class TestTokenAccounting:
    def test_estimate_tokens_is_deterministic_and_positive(self) -> None:
        assert estimate_tokens("") == 1
        assert estimate_tokens("x" * 400) == 100
        assert estimate_tokens("hello world") == estimate_tokens("hello world")

    def test_best_of_n_tracks_tokens_per_problem(self, problems: list) -> None:
        runner = make_runner(MockModelClient(solutions_for(problems)))
        report = asyncio.run(runner.evaluate(problems, TrajectoryStrategy.BEST_OF_N, samples=3))
        assert report.total_prompt_tokens > 0
        assert report.total_completion_tokens > 0
        assert report.total_tokens == report.total_prompt_tokens + report.total_completion_tokens
        for summary in report.problems:
            expected_prompt = sum(o.prompt_tokens for o in summary.outcomes)
            assert summary.prompt_tokens == expected_prompt
            assert summary.completion_tokens == sum(o.completion_tokens for o in summary.outcomes)
            # prompt tokens dominate because the full task prompt repeats per sample
            assert summary.prompt_tokens >= summary.samples_total * 10


class TestBestOfN:
    def test_perfect_mock_solves_every_problem(self, problems: list) -> None:
        runner = make_runner(MockModelClient(solutions_for(problems)))
        report = asyncio.run(runner.evaluate(problems, TrajectoryStrategy.BEST_OF_N, samples=4))
        assert report.strategy == "best-of-n"
        assert all(summary.solved is True for summary in report.problems)
        assert all(0 <= (summary.selected_sample or 0) < 4 for summary in report.problems)
        assert all(summary.passed_count == 4 for summary in report.problems)
        assert not report.error_counts

    def test_all_failing_samples_leave_problem_unsolved(self, problems: list) -> None:
        client = MockModelClient(
            solutions_for(problems), corruption="wrong_answer", fail_period=1, fail_offset=0
        )
        report = asyncio.run(
            make_runner(client).evaluate(problems, TrajectoryStrategy.BEST_OF_N, samples=2)
        )
        assert all(summary.solved is False for summary in report.problems)
        assert all(summary.selected_sample is None for summary in report.problems)
        assert report.error_counts.get(ErrorCategory.ASSERTION_FAIL.value) == len(problems) * 2

    def test_selected_sample_is_first_passing_trajectory(self, problems: list) -> None:
        # sample index 0 fails, index >= 1 passes: selected must be exactly 1
        client = MockModelClient(
            solutions_for(problems), corruption="wrong_answer", fail_period=2, fail_offset=0
        )
        report = asyncio.run(
            make_runner(client).evaluate(problems, TrajectoryStrategy.BEST_OF_N, samples=2)
        )
        for summary in report.problems:
            assert summary.selected_sample == 1
            assert summary.outcomes[0].status == ErrorCategory.ASSERTION_FAIL.value


class TestSequentialRepair:
    def test_repair_recovers_after_initial_failure(self, problems: list) -> None:
        client = MockModelClient(
            solutions_for(problems), corruption="wrong_answer", fail_period=2, fail_offset=0
        )
        report = asyncio.run(
            make_runner(client).evaluate(
                problems, TrajectoryStrategy.SEQUENTIAL_REPAIR, max_repair_turns=2
            )
        )
        assert report.strategy == "sequential-repair"
        assert report.max_repair_turns == 2
        for summary in report.problems:
            assert summary.solved is True
            assert summary.selected_sample == 1
            first, second = summary.outcomes[0], summary.outcomes[1]
            assert first.turn_index == 0 and second.turn_index == 1
            assert second.passed

    def test_max_turns_bound_the_rollout(self, problems: list) -> None:
        client = MockModelClient(
            solutions_for(problems), corruption="wrong_answer", fail_period=1, fail_offset=0
        )
        report = asyncio.run(
            make_runner(client).evaluate(
                problems, TrajectoryStrategy.SEQUENTIAL_REPAIR, max_repair_turns=2
            )
        )
        for summary in report.problems:
            assert len(summary.outcomes) == 3  # initial attempt + 2 repair turns
            assert summary.solved is False
            assert summary.selected_sample is None

    def test_flat_strategy_rejected_by_search_runner(self, problems: list) -> None:
        runner = make_runner(MockModelClient(solutions_for(problems)))
        with pytest.raises(ValueError, match="flat"):
            asyncio.run(runner.evaluate(problems, TrajectoryStrategy.FLAT))


class TestRepairPrompt:
    def test_repair_prompt_embeds_failure_feedback(self, problems: list) -> None:
        base = build_prompt(problems[0])
        repaired = build_repair_prompt(base, 1, "AssertionFail", "expected '3', got '4'")
        assert "# repair_turn: 1" in repaired
        assert "# previous_failure_category: AssertionFail" in repaired
        assert "expected '3', got '4'" in repaired
        assert repaired.startswith(base)


class TestReportCompatibility:
    def test_search_report_serializes_round_trip(self, problems: list) -> None:
        from src.eval.metrics import EvaluationReport

        runner = make_runner(MockModelClient(solutions_for(problems)))
        report = asyncio.run(runner.evaluate(problems, TrajectoryStrategy.BEST_OF_N, samples=2))
        restored = EvaluationReport.model_validate_json(report.model_dump_json())
        assert restored.strategy == "best-of-n"
        assert restored.total_tokens == report.total_tokens
