"""Test-time compute scaling strategies over generated benchmark problems.

Two multi-sample inference strategies are supported on top of plain flat
sampling:

``best-of-n``
    Draw ``samples`` independent trajectories, execute every one against the
    problem's dynamic tests, and select the first trajectory that passes all
    of them.

``sequential-repair``
    Sample an initial attempt, then feed compiler tracebacks and failed
    assertion diffs back to the model for up to ``max_repair_turns`` repair
    rounds until a submission passes every test.

Both strategies track prompt/completion token expenditure per problem so that
compute-vs-accuracy Pareto analytics can be produced afterwards.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from enum import StrEnum

from src.core.sandbox import SandboxLimits
from src.core.schema import VerifiedProblem, utcnow
from src.eval.client import BaseModelClient, Completion
from src.eval.metrics import (
    PASSED_STATUS,
    EvaluationReport,
    LatencySummary,
    ProblemSummary,
    SampleOutcome,
    aggregate_pass_at_k,
)
from src.eval.runner import (
    ChildRSSMonitor,
    build_prompt,
    run_generated_code,
)

_DEFAULT_KS: tuple[int, ...] = (1, 2, 3, 5, 10)


class TrajectoryStrategy(StrEnum):
    """Supported test-time compute strategies."""

    FLAT = "flat"
    BEST_OF_N = "best-of-n"
    SEQUENTIAL_REPAIR = "sequential-repair"


def build_repair_prompt(
    base_prompt: str,
    turn_index: int,
    error_category: str,
    detail: str | None,
) -> str:
    """Append structured failure feedback to ``base_prompt`` for a repair turn."""
    diagnostic = (detail or "no diagnostic available").strip()
    return "\n".join(
        [
            base_prompt,
            "",
            f"# repair_turn: {turn_index}",
            f"# previous_failure_category: {error_category}",
            "# diagnostic:",
            diagnostic,
            "",
            "Your previous submission failed as described above. Fix the bug and",
            "respond with the complete corrected Python program (code only).",
        ]
    )


class SearchRunner:
    """Executes best-of-N or sequential self-repair rollouts per problem."""

    def __init__(
        self,
        client: BaseModelClient,
        *,
        limits: SandboxLimits | None = None,
        concurrency: int = 4,
        ks: Sequence[int] = _DEFAULT_KS,
    ) -> None:
        self.client = client
        self.limits = limits or SandboxLimits(cpu_seconds=5.0, grace_seconds=0.5)
        self.concurrency = max(1, concurrency)
        self.ks = tuple(sorted({k for k in ks if k > 0}))

    async def evaluate(
        self,
        problems: Sequence[VerifiedProblem],
        strategy: TrajectoryStrategy,
        *,
        samples: int = 5,
        max_repair_turns: int = 3,
        dataset_path: str = "<memory>",
        progress_callback: Callable[[int], None] | None = None,
    ) -> EvaluationReport:
        """Run ``strategy`` for every problem and aggregate a report."""
        if strategy is TrajectoryStrategy.FLAT:
            raise ValueError("use EvaluationRunner for flat sampling; SearchRunner requires search")
        if samples <= 0:
            raise ValueError(f"samples must be positive, got {samples}")
        if max_repair_turns < 0:
            raise ValueError(f"max_repair_turns must be >= 0, got {max_repair_turns}")

        semaphore = asyncio.Semaphore(self.concurrency)
        monitor = ChildRSSMonitor()
        summaries: list[ProblemSummary] = []
        execution_latencies: list[float] = []
        completion_latencies: list[float] = []
        error_counts: Counter[str] = Counter()

        for offset, problem in enumerate(problems):
            if strategy is TrajectoryStrategy.BEST_OF_N:
                summary, comp_latencies = await self._run_best_of_n(
                    problem, samples, monitor, semaphore
                )
            else:
                summary, comp_latencies = await self._run_sequential_repair(
                    problem, samples, max_repair_turns, monitor, semaphore
                )
            summaries.append(summary)
            execution_latencies.extend(outcome.duration_ms for outcome in summary.outcomes)
            completion_latencies.extend(comp_latencies)
            for outcome in summary.outcomes:
                if not outcome.passed:
                    error_counts[outcome.status] += 1
            if progress_callback is not None:
                progress_callback(offset + 1)

        total_prompt = sum(s.prompt_tokens for s in summaries)
        total_completion = sum(s.completion_tokens for s in summaries)
        return EvaluationReport(
            model_name=self.client.model_name,
            dataset_path=dataset_path,
            created_at=utcnow(),
            num_problems=len(summaries),
            samples_per_problem=samples,
            problems=summaries,
            aggregate_pass_at_k={
                key: round(value, 6)
                for key, value in aggregate_pass_at_k(summaries, self.ks).items()
            },
            execution_latency=LatencySummary.from_values(execution_latencies),
            completion_latency=LatencySummary.from_values(completion_latencies),
            error_counts=dict(error_counts),
            peak_memory_mb=monitor.peak_mb(),
            strategy=strategy.value,
            max_repair_turns=(
                max_repair_turns if strategy is TrajectoryStrategy.SEQUENTIAL_REPAIR else 0
            ),
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
        )

    # ------------------------------------------------------------------ #
    # Strategies                                                         #
    # ------------------------------------------------------------------ #

    async def _sample_once(self, prompt: str) -> Completion:
        return await self.client.complete(prompt)

    async def _run_best_of_n(
        self,
        problem: VerifiedProblem,
        samples: int,
        monitor: ChildRSSMonitor,
        semaphore: asyncio.Semaphore,
    ) -> tuple[ProblemSummary, list[float]]:
        prompt = build_prompt(problem)
        completions: list[Completion] = list(
            await asyncio.gather(*(self._sample_once(prompt) for _ in range(samples)))
        )
        completion_latencies = [c.latency_ms for c in completions]
        outcomes: list[SampleOutcome] = []
        selected: int | None = None
        for index, completion in enumerate(completions):
            outcome = await run_generated_code(
                completion.text,
                problem,
                index,
                monitor,
                semaphore,
                limits=self.limits,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
            )
            outcomes.append(outcome)
            if selected is None and outcome.passed:
                selected = index

        summary = self._summary_from_outcomes(
            problem, outcomes, solved=selected is not None, selected_sample=selected
        )
        return summary, completion_latencies

    async def _run_sequential_repair(
        self,
        problem: VerifiedProblem,
        samples: int,
        max_repair_turns: int,
        monitor: ChildRSSMonitor,
        semaphore: asyncio.Semaphore,
    ) -> tuple[ProblemSummary, list[float]]:
        del samples  # trajectory length is governed by max_repair_turns instead
        base_prompt = build_prompt(problem)
        prompt = base_prompt
        outcomes: list[SampleOutcome] = []
        selected: int | None = None
        completion_latencies: list[float] = []

        for turn in range(max_repair_turns + 1):
            completion = await self._sample_once(prompt)
            completion_latencies.append(completion.latency_ms)
            outcome = await run_generated_code(
                completion.text,
                problem,
                turn,
                monitor,
                semaphore,
                limits=self.limits,
                turn_index=turn,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
            )
            outcomes.append(outcome)
            if outcome.passed:
                selected = turn
                break
            prompt = build_repair_prompt(base_prompt, turn + 1, outcome.status, outcome.detail)

        summary = self._summary_from_outcomes(
            problem, outcomes, solved=selected is not None, selected_sample=selected
        )
        return summary, completion_latencies

    def _summary_from_outcomes(
        self,
        problem: VerifiedProblem,
        outcomes: list[SampleOutcome],
        *,
        solved: bool,
        selected_sample: int | None,
    ) -> ProblemSummary:
        passed_count = sum(1 for outcome in outcomes if outcome.status == PASSED_STATUS)
        return ProblemSummary(
            problem_id=problem.spec.id,
            domain=problem.spec.domain,
            variant=problem.spec.variant,
            difficulty=problem.spec.difficulty.value,
            samples_total=len(outcomes),
            passed_count=passed_count,
            outcomes=outcomes,
            solved=solved,
            selected_sample=selected_sample,
            prompt_tokens=sum(outcome.prompt_tokens for outcome in outcomes),
            completion_tokens=sum(outcome.completion_tokens for outcome in outcomes),
        )


__all__ = ["SearchRunner", "TrajectoryStrategy", "build_repair_prompt"]
