"""Z3 SMT solver wrapper providing satisfiability and uniqueness verification."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import NamedTuple, TypeAlias

from z3 import BoolRef, IntNumRef, IntVal, ModelRef, Or, Solver, sat, unknown, unsat

from src.core.schema import VerificationResult

ConstraintExpr: TypeAlias = BoolRef
IntVariable: TypeAlias = IntNumRef


class Z3Verifier:
    """Verify Z3 constraint systems under a hard timeout.

    The verifier answers two questions about a conjunction of constraints:

    * *Satisfiability* -- does any model exist?
    * *Uniqueness* -- is there exactly one model over the chosen variables?

    Uniqueness is proven by model exclusion: after obtaining a witness model, a
    blocking clause (``Or(v != witness_v ...)``) is added and the solver is
    re-queried. ``unsat`` on the blocked system proves uniqueness; ``sat``
    exposes a counterexample; ``unknown`` means the proof did not finish within
    the configured timeout.

    Every solver invocation runs with Z3's ``timeout`` option so that hard or
    undecidable queries return ``unknown`` instead of hanging.
    """

    DEFAULT_TIMEOUT_MS: int = 5000
    DEFAULT_MAX_MEMORY_MB: int = 2048

    def __init__(
        self,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")
        if max_memory_mb <= 0:
            raise ValueError(f"max_memory_mb must be positive, got {max_memory_mb}")
        self.timeout_ms = timeout_ms
        self.max_memory_mb = max_memory_mb

    def _make_solver(self) -> Solver:
        solver = Solver()
        solver.set("timeout", self.timeout_ms)
        solver.set("max_memory", self.max_memory_mb)
        return solver

    @staticmethod
    def _status_of(check_result: object) -> str:
        if check_result == sat:
            return "sat"
        if check_result == unsat:
            return "unsat"
        return "unknown"

    def check(self, constraints: Sequence[ConstraintExpr]) -> VerificationResult:
        """Check satisfiability of ``constraints`` without a uniqueness proof."""
        solver = self._make_solver()
        solver.add(*constraints)
        start = time.perf_counter()
        result = solver.check()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        status = self._status_of(result)
        message = (
            f"solver returned 'unknown' within timeout_ms={self.timeout_ms}"
            if status == "unknown"
            else None
        )
        return VerificationResult(
            status=status,  # type: ignore[arg-type]
            unique=None,
            duration_ms=elapsed_ms,
            models_blocked=0,
            message=message,
        )

    def find_unique_solution(
        self,
        constraints: Sequence[ConstraintExpr],
        variables: Sequence[IntVariable],
    ) -> UniqueOutcome:
        """Find a solution to ``constraints`` and prove whether it is unique.

        Args:
            constraints: Z3 boolean expressions conjoined into the query.
            variables: Integer variables whose joint assignment defines "the
                solution". Two models agreeing on all of them are identical.

        Returns:
            A :class:`UniqueOutcome` pairing a :class:`VerificationResult` with
            the witness assignment (``None`` when no model exists).
        """
        solver = self._make_solver()
        solver.add(*constraints)

        total_ms = 0.0
        start = time.perf_counter()
        first_check = solver.check()
        total_ms += (time.perf_counter() - start) * 1000.0

        if first_check != sat:
            status = self._status_of(first_check)
            message = (
                f"solver returned 'unknown' within timeout_ms={self.timeout_ms}"
                if status == "unknown"
                else None
            )
            outcome = VerificationResult(
                status=status,  # type: ignore[arg-type]
                unique=None,
                duration_ms=total_ms,
                models_blocked=0,
                message=message,
            )
            return UniqueOutcome(result=outcome, witness=None)

        values = _extract_values(solver.model(), variables)
        current_assignment = [values[str(var)] for var in variables]

        blocked = 0
        unique: bool | None = None
        while True:
            blocker = Or(
                *[
                    var != IntVal(value)
                    for var, value in zip(variables, current_assignment, strict=True)
                ]
            )
            solver.add(blocker)
            blocked += 1

            start = time.perf_counter()
            blocked_check = solver.check()
            total_ms += (time.perf_counter() - start) * 1000.0

            if blocked_check == unsat:
                unique = True
                break
            if blocked_check == unknown:
                outcome = VerificationResult(
                    status="sat",
                    unique=None,
                    duration_ms=total_ms,
                    models_blocked=blocked,
                    message=(
                        "uniqueness undecided: solver returned 'unknown' "
                        f"within timeout_ms={self.timeout_ms}"
                    ),
                )
                return UniqueOutcome(result=outcome, witness=values)
            current_assignment = [
                _extract_values(solver.model(), variables)[str(var)] for var in variables
            ]
            unique = False
            break

        outcome = VerificationResult(
            status="sat",
            unique=unique,
            duration_ms=total_ms,
            models_blocked=blocked,
            message=None if unique else "a second distinct model was found",
        )
        return UniqueOutcome(result=outcome, witness=values)

    def is_uniquely_satisfiable(
        self,
        constraints: Sequence[ConstraintExpr],
        variables: Sequence[IntVariable],
    ) -> bool | None:
        """Return ``True`` iff exactly one model exists, ``False`` otherwise.

        ``None`` is returned when satisfiability or uniqueness could not be
        decided within the timeout.
        """
        outcome = self.find_unique_solution(constraints, variables)
        if outcome.result.status == "unsat":
            return False
        return outcome.result.unique


class Witness(NamedTuple):
    """A concrete assignment extracted from a Z3 model."""

    values: dict[str, int]
    duration_ms: float


class UniqueOutcome(NamedTuple):
    """Result of :meth:`Z3Verifier.find_unique_solution`."""

    result: VerificationResult
    witness: dict[str, int] | None


def _extract_values(model: ModelRef, variables: Sequence[IntVariable]) -> dict[str, int]:
    values: dict[str, int] = {}
    for variable in variables:
        evaluated = model.eval(variable, model_completion=True)
        values[str(variable)] = int(evaluated.as_long())
    return values


__all__ = ["ConstraintExpr", "IntVariable", "UniqueOutcome", "Witness", "Z3Verifier"]
