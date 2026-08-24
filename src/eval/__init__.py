"""Model evaluation harness: clients, metrics, and the async runner."""

from __future__ import annotations

from src.eval.client import (
    BaseModelClient,
    Completion,
    CorruptionMode,
    MockModelClient,
    OpenAICompatibleClient,
)
from src.eval.metrics import (
    ErrorCategory,
    EvaluationReport,
    LatencySummary,
    ProblemSummary,
    SampleOutcome,
    aggregate_pass_at_k,
    percentile,
    unbiased_pass_at_k,
)
from src.eval.runner import (
    EvaluationRunner,
    build_prompt,
    classify_execution,
    extract_code,
)

__all__ = [
    "BaseModelClient",
    "Completion",
    "CorruptionMode",
    "ErrorCategory",
    "EvaluationReport",
    "EvaluationRunner",
    "LatencySummary",
    "MockModelClient",
    "OpenAICompatibleClient",
    "ProblemSummary",
    "SampleOutcome",
    "aggregate_pass_at_k",
    "build_prompt",
    "classify_execution",
    "extract_code",
    "percentile",
    "unbiased_pass_at_k",
]
