"""Async evaluation orchestrator: prompts, sampling, sandbox execution, metrics."""

from __future__ import annotations

import asyncio
import json
import re
import signal
import time
from collections import Counter
from collections.abc import Callable, Sequence

from src.core.sandbox import SandboxLimits, run_python
from src.core.schema import VerifiedProblem, utcnow
from src.eval.client import BaseModelClient
from src.eval.metrics import (
    PASSED_STATUS,
    ErrorCategory,
    EvaluationReport,
    LatencySummary,
    ProblemSummary,
    SampleOutcome,
    aggregate_pass_at_k,
)

_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DEFAULT_KS: tuple[int, ...] = (1, 2, 3, 5, 10)


def extract_code(response: str) -> str:
    """Extract Python source from a model response.

    Returns the concatenation of all markdown code fences; responses without
    fences are treated as raw code.
    """
    blocks = [match.group(1).strip() for match in _CODE_FENCE.finditer(response)]
    if not blocks:
        return response.strip()
    return "\n\n".join(blocks)


def build_prompt(problem: VerifiedProblem) -> str:
    """Render the canonical harness prompt for ``problem``."""
    payload = problem.test_cases[0].input if problem.test_cases else {}
    return "\n".join(
        [
            "You are an expert competitive programmer.",
            "",
            f"# problem_id: {problem.spec.id}",
            f"# domain: {problem.spec.domain}",
            f"# variant: {problem.spec.variant}",
            f"# difficulty: {problem.spec.difficulty.value}",
            "",
            problem.spec.statement,
            "",
            "Input (JSON):",
            json.dumps(payload, sort_keys=True),
            "",
            "Write a complete Python 3 program that reads exactly this JSON object",
            "from stdin and prints the answer on a single line.",
            "Respond with code only.",
        ]
    )


class _ChildRSSMonitor:
    """Tracks the high-water mark of reaped child processes' peak RSS (MB)."""

    def __init__(self) -> None:
        import platform
        import resource

        self._resource = resource
        self._scale = 1.0 / (1024.0 * 1024.0) if platform.system() == "Darwin" else 1.0 / 1024.0

    def peak_mb(self) -> float:
        return self._resource.getrusage(self._resource.RUSAGE_CHILDREN).ru_maxrss * self._scale


ChildRSSMonitor = _ChildRSSMonitor


class EvaluationRunner:
    """Samples a model against verified problems and scores the executions."""

    def __init__(
        self,
        client: BaseModelClient,
        *,
        samples: int = 5,
        limits: SandboxLimits | None = None,
        concurrency: int = 4,
        ks: Sequence[int] = _DEFAULT_KS,
    ) -> None:
        if samples <= 0:
            raise ValueError(f"samples must be positive, got {samples}")
        self.client = client
        self.samples = samples
        self.limits = limits or SandboxLimits(cpu_seconds=5.0, grace_seconds=0.5)
        self.concurrency = max(1, concurrency)
        self.ks = tuple(sorted({k for k in ks if k > 0}))

    async def evaluate(
        self,
        problems: Sequence[VerifiedProblem],
        *,
        dataset_path: str = "<memory>",
        progress_callback: Callable[[int], None] | None = None,
    ) -> EvaluationReport:
        """Run the full evaluation loop over ``problems``."""
        exec_semaphore = asyncio.Semaphore(self.concurrency)
        monitor = _ChildRSSMonitor()
        summaries: list[ProblemSummary] = []
        execution_latencies: list[float] = []
        completion_latencies: list[float] = []
        error_counts: Counter[str] = Counter()

        for offset, problem in enumerate(problems):
            prompt = build_prompt(problem)
            completions = await asyncio.gather(
                *(self.client.complete(prompt) for _ in range(self.samples))
            )
            outcomes: list[SampleOutcome] = []
            for index, completion in enumerate(completions):
                completion_latencies.append(completion.latency_ms)
                outcome = await self._execute_sample(
                    completion.text,
                    problem,
                    index,
                    monitor,
                    exec_semaphore,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )
                execution_latencies.append(outcome.duration_ms)
                if not outcome.passed:
                    error_counts[outcome.status] += 1
                outcomes.append(outcome)
            passed_count = sum(1 for outcome in outcomes if outcome.passed)
            summaries.append(
                ProblemSummary(
                    problem_id=problem.spec.id,
                    domain=problem.spec.domain,
                    variant=problem.spec.variant,
                    difficulty=problem.spec.difficulty.value,
                    samples_total=len(outcomes),
                    passed_count=passed_count,
                    outcomes=outcomes,
                    prompt_tokens=sum(o.prompt_tokens for o in outcomes),
                    completion_tokens=sum(o.completion_tokens for o in outcomes),
                )
            )
            if progress_callback is not None:
                progress_callback(offset + 1)

        return EvaluationReport(
            model_name=self.client.model_name,
            dataset_path=dataset_path,
            created_at=utcnow(),
            num_problems=len(summaries),
            samples_per_problem=self.samples,
            problems=summaries,
            aggregate_pass_at_k={
                key: round(value, 6)
                for key, value in aggregate_pass_at_k(summaries, self.ks).items()
            },
            execution_latency=LatencySummary.from_values(execution_latencies),
            completion_latency=LatencySummary.from_values(completion_latencies),
            error_counts=dict(error_counts),
            peak_memory_mb=monitor.peak_mb(),
            total_prompt_tokens=sum(s.prompt_tokens for s in summaries),
            total_completion_tokens=sum(s.completion_tokens for s in summaries),
        )

    async def _execute_sample(
        self,
        response: str,
        problem: VerifiedProblem,
        index: int,
        monitor: _ChildRSSMonitor,
        semaphore: asyncio.Semaphore,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> SampleOutcome:
        return await run_generated_code(
            response,
            problem,
            index,
            monitor,
            semaphore,
            limits=self.limits,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


async def run_generated_code(
    response: str,
    problem: VerifiedProblem,
    index: int,
    monitor: _ChildRSSMonitor,
    semaphore: asyncio.Semaphore,
    *,
    limits: SandboxLimits,
    turn_index: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> SampleOutcome:
    """Compile and sandbox-execute one model response against all test cases."""
    started = time.perf_counter()
    source = extract_code(response)
    try:
        compile(source, "<sample>", "exec")
    except SyntaxError as error:
        return SampleOutcome(
            index=index,
            status=ErrorCategory.SYNTAX_ERROR.value,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            memory_mb=None,
            detail=f"{error.msg} (line {error.lineno})",
            turn_index=turn_index,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    status: str = PASSED_STATUS
    detail: str | None = None
    duration_ms = 0.0
    stdout_tail = ""
    for test_case in problem.test_cases:
        async with semaphore:
            result = await run_python(
                source,
                stdin_data=json.dumps(test_case.input),
                limits=limits,
            )
        duration_ms += result.duration_ms
        stdout_tail = result.stdout.strip()[-200:]
        status, detail = classify_execution(result, test_case.expected_output)
        if status != PASSED_STATUS:
            break

    return SampleOutcome(
        index=index,
        status=status,
        duration_ms=duration_ms,
        memory_mb=round(monitor.peak_mb(), 3),
        stdout_tail=stdout_tail,
        detail=detail,
        turn_index=turn_index,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def classify_execution(result: object, expected_output: object) -> tuple[str, str | None]:
    """Map a sandbox result onto the pass/fail taxonomy.

    Returns ``(PASSED_STATUS, None)`` on success and an :class:`ErrorCategory`
    value with a human-readable detail otherwise.
    """
    from src.core.sandbox import SandboxResult

    assert isinstance(result, SandboxResult)
    if result.timed_out:
        return ErrorCategory.TIMEOUT.value, "wall-clock watchdog triggered"
    if result.returncode is not None and result.returncode < 0:
        signal_number = -result.returncode
        stderr_head = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
        if signal_number == signal.SIGKILL:
            return ErrorCategory.OOM.value, f"SIGKILL: {stderr_head}"
        if signal_number == signal.SIGXCPU:
            return ErrorCategory.TIMEOUT.value, f"CPU limit (SIGXCPU): {stderr_head}"
        return (
            ErrorCategory.RUNTIME_ERROR.value,
            f"terminated by signal {signal_number}: {stderr_head}",
        )
    if result.returncode not in (0, None):
        stderr_tail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
        if "MemoryError" in result.stderr:
            return ErrorCategory.OOM.value, stderr_tail
        if "SyntaxError" in result.stderr:
            return ErrorCategory.SYNTAX_ERROR.value, stderr_tail
        return ErrorCategory.RUNTIME_ERROR.value, stderr_tail

    produced_lines = [line.strip() for line in result.stdout.strip().splitlines()]
    produced = produced_lines[-1] if produced_lines else ""
    if produced != str(expected_output):
        return (
            ErrorCategory.ASSERTION_FAIL.value,
            f"expected {str(expected_output)!r}, got {produced!r}",
        )
    return PASSED_STATUS, None


__all__ = [
    "ChildRSSMonitor",
    "EvaluationRunner",
    "build_prompt",
    "classify_execution",
    "extract_code",
    "run_generated_code",
]
