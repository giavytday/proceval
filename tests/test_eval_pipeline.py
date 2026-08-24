"""End-to-end tests for the mock evaluation pipeline."""

from __future__ import annotations

import asyncio

import pytest

from src.core.sandbox import SandboxLimits
from src.eval.client import MockModelClient, extract_problem_id
from src.eval.metrics import ErrorCategory, EvaluationReport
from src.eval.runner import EvaluationRunner, build_prompt, classify_execution, extract_code
from src.generators.array_invariants import ArrayInvariantsGenerator


@pytest.fixture(scope="module")
def problems() -> list:
    generator = ArrayInvariantsGenerator(difficulty="easy", variants=["equilibrium_index"])
    return [generator.generate(seed) for seed in range(3)]


def make_runner(client, samples: int = 3) -> EvaluationRunner:
    return EvaluationRunner(
        client,
        samples=samples,
        limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25),
    )


class TestPromptAndExtraction:
    def test_prompt_contains_markers_and_payload(self, problems: list) -> None:
        prompt = build_prompt(problems[0])
        assert f"# problem_id: {problems[0].spec.id}" in prompt
        assert '"array"' in prompt
        assert extract_problem_id(prompt) == problems[0].spec.id

    def test_extract_code_handles_fenced_and_raw(self) -> None:
        fenced = "intro\n```python\nprint(1)\n```\noutro"
        assert extract_code(fenced) == "print(1)"
        assert extract_code("print(2)") == "print(2)"
        multi = "```python\na = 1\n```mid```python\nb = 2\n```"
        assert "a = 1" in extract_code(multi) and "b = 2" in extract_code(multi)


class TestMockPipeline:
    def test_perfect_mock_achieves_full_pass_at_k(self, problems: list) -> None:
        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        runner = make_runner(MockModelClient(solutions), samples=3)
        report = asyncio.run(runner.evaluate(problems))

        assert report.num_problems == 3
        assert all(problem.passed_count == 3 for problem in report.problems)
        assert report.aggregate_pass_at_k["1"] == pytest.approx(1.0)
        assert report.aggregate_pass_at_k["3"] == pytest.approx(1.0)
        assert not report.error_counts
        assert report.execution_latency.count == 9
        assert report.peak_memory_mb >= 0.0

    def test_wrong_answer_corruption_categorizes_assertion_fail(self, problems: list) -> None:
        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        client = MockModelClient(solutions, corruption="wrong_answer", fail_period=3, fail_offset=2)
        runner = make_runner(client, samples=3)
        report = asyncio.run(runner.evaluate(problems))

        assert report.error_counts.get(ErrorCategory.ASSERTION_FAIL.value) == len(problems)
        for problem in report.problems:
            assert problem.passed_count == 2
            statuses = {outcome.status for outcome in problem.outcomes}
            assert statuses == {"passed", ErrorCategory.ASSERTION_FAIL.value}
            # unbiased pass@1 with n=3, c=2 -> 1 - C(1,1)/C(3,1)
            assert problem.pass_at_k(1) == pytest.approx(2 / 3)

    def test_syntax_error_corruption_is_detected(self, problems: list) -> None:
        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        client = MockModelClient(solutions, corruption="syntax_error", fail_period=1, fail_offset=0)
        runner = make_runner(client, samples=1)
        report = asyncio.run(runner.evaluate(problems))
        assert report.error_counts.get(ErrorCategory.SYNTAX_ERROR.value) == len(problems)
        first = report.problems[0].outcomes[0]
        assert "invalid syntax" in (first.detail or "")

    def test_infinite_loop_corruption_times_out(self, problems: list) -> None:
        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        client = MockModelClient(
            solutions, corruption="infinite_loop", fail_period=1, fail_offset=0
        )
        runner = make_runner(client, samples=1)
        report = asyncio.run(runner.evaluate(problems))
        assert report.error_counts.get(ErrorCategory.TIMEOUT.value) == len(problems)

    def test_report_json_round_trip(self, problems: list) -> None:
        solutions = {problem.spec.id: problem.spec.reference_solution for problem in problems}
        report = asyncio.run(make_runner(MockModelClient(solutions), samples=1).evaluate(problems))
        restored = EvaluationReport.model_validate_json(report.model_dump_json())
        assert restored.num_problems == report.num_problems
        assert restored.aggregate_pass_at_k == report.aggregate_pass_at_k


class TestExecutionClassification:
    def test_direct_classification_buckets(self) -> None:
        from src.core.sandbox import SandboxResult

        ok = SandboxResult("7\n", "", 0, False, False, 5.0)
        wrong = SandboxResult("9\n", "", 0, False, False, 5.0)
        crashed = SandboxResult("", "Traceback ... ValueError", 1, False, False, 5.0)
        timed_out = SandboxResult("", "", -9, True, True, 1000.0)
        oom = SandboxResult("", "MemoryError", -9, False, True, 50.0)

        assert classify_execution(ok, 7)[0] == "passed"
        status, detail = classify_execution(wrong, 7)
        assert status == ErrorCategory.ASSERTION_FAIL.value and "9" in detail
        assert classify_execution(crashed, 7)[0] == ErrorCategory.RUNTIME_ERROR.value
        assert classify_execution(timed_out, 7)[0] == ErrorCategory.TIMEOUT.value
        assert classify_execution(oom, 7)[0] == ErrorCategory.OOM.value
