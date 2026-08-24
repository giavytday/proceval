"""Unit tests for the Z3 verifier wrapper."""

from __future__ import annotations

import time

import pytest
from z3 import And, Int

from src.core.verifier import Z3Verifier


class TestSatAndUnsat:
    def test_check_reports_sat(self) -> None:
        x = Int("x")
        result = Z3Verifier().check([x > 5])
        assert result.status == "sat"
        assert result.unique is None
        assert result.duration_ms >= 0.0

    def test_check_reports_unsat(self) -> None:
        x = Int("x")
        result = Z3Verifier().check([x > 0, x < 0])
        assert result.status == "unsat"

    def test_find_unique_solution_reports_unsat_without_witness(self) -> None:
        x = Int("x")
        outcome = Z3Verifier().find_unique_solution([x > 0, x < -1], [x])
        assert outcome.result.status == "unsat"
        assert outcome.result.unique is None
        assert outcome.witness is None

    def test_empty_constraint_system_is_sat(self) -> None:
        result = Z3Verifier().check([])
        assert result.status == "sat"


class TestUniqueness:
    def test_single_solution_is_proven_unique(self) -> None:
        x = Int("x")
        outcome = Z3Verifier().find_unique_solution([x == 3], [x])
        assert outcome.result.status == "sat"
        assert outcome.result.unique is True
        assert outcome.witness == {"x": 3}
        assert outcome.result.models_blocked >= 1

    def test_multiple_solutions_are_detected(self) -> None:
        x, y = Int("x"), Int("y")
        constraints = [x + y == 7, x >= 0, y >= 0]
        outcome = Z3Verifier().find_unique_solution(constraints, [x, y])
        assert outcome.result.status == "sat"
        assert outcome.result.unique is False
        assert outcome.witness is not None
        assert sum(outcome.witness.values()) == 7

    def test_joint_assignment_defines_identity(self) -> None:
        x, y = Int("x"), Int("y")
        unique_constraints = [x + 2 * y == 11, x == 3]
        outcome = Z3Verifier().find_unique_solution(unique_constraints, [x, y])
        assert outcome.result.unique is True
        assert outcome.witness == {"x": 3, "y": 4}

    def test_is_uniquely_satisfiable_predicate(self) -> None:
        x = Int("x")
        verifier = Z3Verifier()
        assert verifier.is_uniquely_satisfiable([And(x >= 0, x <= 0)], [x]) is True
        assert verifier.is_uniquely_satisfiable([x >= 0], [x]) is False
        assert verifier.is_uniquely_satisfiable([x > 1, x < 1], [x]) is False


class TestTimeouts:
    def test_default_timeout_is_five_seconds(self) -> None:
        verifier = Z3Verifier()
        assert Z3Verifier.DEFAULT_TIMEOUT_MS == 5000
        assert verifier.timeout_ms == 5000

    def test_invalid_configuration_rejected(self) -> None:
        with pytest.raises(ValueError):
            Z3Verifier(timeout_ms=0)
        with pytest.raises(ValueError):
            Z3Verifier(max_memory_mb=-1)

    def test_hard_problem_returns_unknown_quickly(self) -> None:
        semiprime = 999_999_937 * 999_999_893
        factor_a, factor_b = Int("factor_a"), Int("factor_b")
        constraints = [factor_a * factor_b == semiprime, factor_a >= 2, factor_b >= 2]
        verifier = Z3Verifier(timeout_ms=200)

        start = time.perf_counter()
        outcome = verifier.find_unique_solution(constraints, [factor_a, factor_b])
        elapsed = time.perf_counter() - start

        assert outcome.result.status == "unknown"
        assert outcome.witness is None
        assert elapsed < 5.0, "timeout must be enforced well below the default budget"
