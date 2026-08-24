"""Pydantic v2 data models for problems, constraints, verification results, and batches."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

SatStatus = Literal["sat", "unsat", "unknown"]


class DifficultyLevel(StrEnum):
    """Parameterized difficulty tiers controlling generated instance sizes.

    Each tier scales the state space of generated instances: array lengths,
    graph vertex counts and edge densities, automaton state counts and input
    string lengths. Generators resolve tier ranges internally while explicit
    constructor overrides always take precedence.
    """

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"

    @classmethod
    def from_value(cls, value: str | DifficultyLevel) -> DifficultyLevel:
        """Coerce ``value`` into a :class:`DifficultyLevel` member."""
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError:
            known = ", ".join(member.value for member in cls)
            raise ValueError(f"unknown difficulty {value!r}; expected one of: {known}") from None


def utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class StrictModel(BaseModel):
    """Base model forbidding unknown fields and allowing arbitrary JSON types."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Constraint(StrictModel):
    """A single named constraint attached to a problem.

    Attributes:
        name: Short machine-friendly identifier (e.g. ``array_bounds``).
        expression: Human-readable formalization or Z3 S-expression of the constraint.
        description: Optional longer explanation of what the constraint guarantees.
    """

    name: str
    expression: str
    description: str | None = None


class ProblemSpec(StrictModel):
    """Full specification of a generated benchmark problem."""

    id: str
    domain: str
    variant: str
    title: str
    statement: str
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    constraints: list[Constraint] = Field(default_factory=list)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    reference_solution: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TestCase(StrictModel):
    """A single input/output pair for a :class:`ProblemSpec`."""

    id: str
    problem_id: str
    input: dict[str, Any]
    expected_output: Any
    explanation: str | None = None
    is_public: bool = True


class VerificationResult(StrictModel):
    """Outcome of a formal (Z3) verification pass.

    Attributes:
        status: Solver status for the existence check.
        unique: ``True`` when uniqueness was proven, ``False`` when a second model
            was found, ``None`` when uniqueness was not established.
        duration_ms: Total wall-clock time spent inside the solver.
        models_blocked: Number of models excluded during the uniqueness proof.
        solver: Identifier of the solving backend.
        message: Optional diagnostics (e.g. timeout explanation).
    """

    status: SatStatus
    unique: bool | None = None
    duration_ms: float = 0.0
    models_blocked: int = 0
    solver: str = "z3"
    message: str | None = None


class VerifiedProblem(StrictModel):
    """A problem spec bundled with its test cases and verification evidence."""

    spec: ProblemSpec
    test_cases: list[TestCase] = Field(default_factory=list)
    verification: VerificationResult


class BenchmarkBatch(StrictModel):
    """A collection of verified problems produced by one generation run."""

    batch_id: str
    domain: str
    generator_name: str
    created_at: datetime = Field(default_factory=utcnow)
    problems: list[VerifiedProblem] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def num_problems(self) -> int:
        return len(self.problems)

    @property
    def mean_verification_ms(self) -> float:
        if not self.problems:
            return 0.0
        total = sum(problem.verification.duration_ms for problem in self.problems)
        return total / len(self.problems)

    @property
    def all_verified_unique(self) -> bool:
        return all(
            p.verification.status == "sat" and p.verification.unique is True for p in self.problems
        )


__all__ = [
    "BenchmarkBatch",
    "Constraint",
    "DifficultyLevel",
    "ProblemSpec",
    "SatStatus",
    "TestCase",
    "VerificationResult",
    "VerifiedProblem",
    "utcnow",
]
