"""Evaluation metrics: unbiased Pass@k, latency statistics, and error taxonomy."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from math import comb

from pydantic import Field

from src.core.schema import StrictModel, utcnow


class ErrorCategory(StrEnum):
    """Buckets for failed sample executions."""

    SYNTAX_ERROR = "SyntaxError"
    TIMEOUT = "Timeout"
    ASSERTION_FAIL = "AssertionFail"
    OOM = "OOM"
    RUNTIME_ERROR = "RuntimeError"


PASSED_STATUS: str = "passed"


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of Pass@k from ``n`` samples with ``c`` correct ones.

    Computes ``1 - C(n-c, k) / C(n, k)``, the probability that a uniformly
    random subset of ``k`` of the ``n`` samples contains at least one correct
    solution (the unbiased estimator popularized by the Codex paper).

    Args:
        n: Total number of sampled responses.
        c: Number of correct responses.
        k: Subset size.

    Raises:
        ValueError: If ``k <= 0``, ``n <= 0``, ``c < 0``, ``c > n``, or ``k > n``.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= c <= n:
        raise ValueError(f"c must be within [0, n], got c={c}, n={n}")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    incorrect = max(n - c, 0)
    if k > incorrect:
        return 1.0
    return 1.0 - comb(incorrect, k) / comb(n, k)


def percentile(values: Sequence[float], quantile: float) -> float:
    """Linear-interpolated percentile of ``values``; empty input yields 0.0."""
    if not values:
        return 0.0
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be within [0, 1], got {quantile}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


class LatencySummary(StrictModel):
    """Descriptive statistics for a collection of latency measurements (ms)."""

    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0

    @classmethod
    def from_values(cls, values: Sequence[float]) -> LatencySummary:
        if not values:
            return cls()
        return cls(
            count=len(values),
            mean_ms=sum(values) / len(values),
            p50_ms=percentile(values, 0.50),
            p95_ms=percentile(values, 0.95),
            min_ms=min(values),
            max_ms=max(values),
        )


class SampleOutcome(StrictModel):
    """Execution result for a single generated sample."""

    index: int
    status: str = PASSED_STATUS
    duration_ms: float = 0.0
    memory_mb: float | None = None
    stdout_tail: str = ""
    detail: str | None = None
    turn_index: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def passed(self) -> bool:
        return self.status == PASSED_STATUS

    @property
    def error_category(self) -> ErrorCategory | None:
        if self.passed:
            return None
        try:
            return ErrorCategory(self.status)
        except ValueError:
            return None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProblemSummary(StrictModel):
    """Aggregated sampling results for one problem."""

    problem_id: str
    domain: str
    variant: str
    difficulty: str
    samples_total: int
    passed_count: int
    outcomes: list[SampleOutcome] = Field(default_factory=list)
    solved: bool | None = None
    selected_sample: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def pass_at_k(self, k: int) -> float:
        """Unbiased Pass@k estimate for this problem."""
        return unbiased_pass_at_k(self.samples_total, self.passed_count, k)

    @property
    def accuracy(self) -> float:
        if self.samples_total <= 0:
            return 0.0
        return self.passed_count / self.samples_total

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class EvaluationReport(StrictModel):
    """Full result of evaluating a model against a generated dataset."""

    model_name: str
    dataset_path: str
    created_at: datetime = Field(default_factory=utcnow)
    num_problems: int = 0
    samples_per_problem: int = 0
    problems: list[ProblemSummary] = Field(default_factory=list)
    aggregate_pass_at_k: dict[str, float] = Field(default_factory=dict)
    execution_latency: LatencySummary = Field(default_factory=LatencySummary)
    completion_latency: LatencySummary = Field(default_factory=LatencySummary)
    error_counts: dict[str, int] = Field(default_factory=dict)
    peak_memory_mb: float = 0.0
    strategy: str = "flat"
    max_repair_turns: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens


def aggregate_pass_at_k(
    summaries: Sequence[ProblemSummary],
    ks: Sequence[int],
) -> dict[str, float]:
    """Average per-problem unbiased Pass@k over problems with ``samples_total >= k``."""
    aggregated: dict[str, float] = {}
    for k in ks:
        eligible = [summary for summary in summaries if summary.samples_total >= k]
        if not eligible:
            continue
        aggregated[str(k)] = sum(s.pass_at_k(k) for s in eligible) / len(eligible)
    return aggregated


__all__ = [
    "ErrorCategory",
    "EvaluationReport",
    "LatencySummary",
    "PASSED_STATUS",
    "ProblemSummary",
    "SampleOutcome",
    "aggregate_pass_at_k",
    "percentile",
    "unbiased_pass_at_k",
]
