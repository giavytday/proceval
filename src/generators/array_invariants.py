"""Procedural generator for bounded array problems with Z3-proven unique answers.

Two variants are produced by this generator:

``equilibrium_index``
    Given a strictly positive integer array, return the unique index ``i``
    whose prefix sum equals its suffix sum. Strict positivity guarantees at
    most one such index; instances are constructed so exactly one exists, and
    Z3 independently re-proves both facts per instance.

``monotonic_split``
    Given a bounded non-decreasing integer array and a threshold ``T`` drawn
    from the array itself, return the smallest index ``k`` with ``A[k] >= T``.
    Minimality makes the defining predicate satisfiable by at most one index;
    again, Z3 re-proves existence and uniqueness per instance.
"""

from __future__ import annotations

import hashlib
import random
import textwrap
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, ClassVar, NamedTuple

from z3 import And, BoolVal, Implies, Int, IntNumRef, IntVal

from src.core.schema import (
    Constraint,
    DifficultyLevel,
    ProblemSpec,
    TestCase,
    VerificationResult,
    VerifiedProblem,
)
from src.core.verifier import ConstraintExpr, Z3Verifier
from src.generators.base import BaseGenerator, GenerationError, register

_EQUILIBRIUM_VAR = "equilibrium_index"
_MONOTONIC_VAR = "split_index"

_MAX_CONSTRUCTION_ATTEMPTS = 512
_SEXPR_LIMIT = 600


class ArrayVariant(StrEnum):
    """Supported procedural variants of the arrays domain."""

    EQUILIBRIUM_INDEX = "equilibrium_index"
    MONOTONIC_SPLIT = "monotonic_split"


def equilibrium_indices(values: Sequence[int]) -> list[int]:
    """Brute-force oracle: every index whose prefix sum equals its suffix sum."""
    total = sum(values)
    prefix = 0
    found: list[int] = []
    for index, value in enumerate(values):
        suffix = total - prefix - value
        if prefix == suffix:
            found.append(index)
        prefix += value
    return found


def first_index_ge(values: Sequence[int], threshold: int) -> int | None:
    """Brute-force oracle: smallest index whose value is ``>= threshold``."""
    for index, value in enumerate(values):
        if value >= threshold:
            return index
    return None


def equilibrium_encoding(values: Sequence[int]) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode the equilibrium-index problem over a concrete array in Z3.

    Returns the constraint system and the symbolic answer variable. An index
    ``i`` is a solution iff the slices before and after ``i`` have equal sums;
    every candidate position is encoded declaratively via an implication.
    """
    n = len(values)
    if n < 3:
        raise ValueError(f"arrays must contain at least 3 elements, got {n}")
    answer = Int(_EQUILIBRIUM_VAR)
    constraints: list[ConstraintExpr] = [answer >= 0, answer < n]
    for candidate in range(n):
        prefix_sum = IntVal(sum(values[:candidate]))
        suffix_sum = IntVal(sum(values[candidate + 1 :]))
        constraints.append(Implies(answer == candidate, prefix_sum == suffix_sum))
    return constraints, answer


def monotonic_split_encoding(
    values: Sequence[int],
    threshold: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode "smallest index with value >= threshold" over a concrete array.

    Index ``k`` is a solution iff ``A[k] >= T`` and every predecessor is ``< T``;
    minimality is baked into the definition, which admits at most one solution.
    The per-candidate definitions are conjoined so that any index violating its
    own definition falsifies the whole system.
    """
    n = len(values)
    if n < 2:
        raise ValueError(f"arrays must contain at least 2 elements, got {n}")
    answer = Int(_MONOTONIC_VAR)
    constraints: list[ConstraintExpr] = [answer >= 0, answer < n]
    for candidate in range(n):
        at_least = IntVal(values[candidate]) >= IntVal(threshold)
        predecessors_below = (
            BoolVal(True)
            if candidate == 0
            else And(*[IntVal(values[j]) < IntVal(threshold) for j in range(candidate)])
        )
        constraints.append(Implies(answer == candidate, And(at_least, predecessors_below)))
    return constraints, answer


def rebuild_constraints(
    metadata: dict[str, Any],
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Rebuild the Z3 encoding stored in a problem's metadata (used by ``verify``)."""
    variant = metadata["variant"]
    array = [int(value) for value in metadata["array"]]
    if variant == ArrayVariant.EQUILIBRIUM_INDEX.value:
        return equilibrium_encoding(array)
    if variant == ArrayVariant.MONOTONIC_SPLIT.value:
        return monotonic_split_encoding(array, int(metadata["threshold"]))
    raise ValueError(f"unknown arrays variant {variant!r}")


class _Instance(NamedTuple):
    """Internal fully-specified instance awaiting verification and assembly."""

    variant: ArrayVariant
    array: list[int]
    expected_answer: int
    answer_var: IntNumRef
    constraints: list[ConstraintExpr]
    title: str
    statement: str
    input_payload: dict[str, Any]
    extra_metadata: dict[str, Any]


_EQUILIBRIUM_STATEMENT = textwrap.dedent(
    """\
    You are given a 0-indexed integer array A of length {n}. Every element is a
    strictly positive integer with 1 <= A[i] <= {vmax}.

    An index i is an equilibrium index when the elements strictly before i sum to
    the same value as the elements strictly after i:

        A[0] + ... + A[i-1]  ==  A[i+1] + ... + A[n-1]

    The provided array contains exactly one equilibrium index; existence and
    uniqueness are formally proven for this instance with the Z3 SMT solver.
    Print that index.
    """
)

_MONOTONIC_STATEMENT = textwrap.dedent(
    """\
    You are given a 0-indexed non-decreasing integer array A of length {n} with
    {low} <= A[i] <= {vmax}, together with an integer threshold T drawn from the
    elements of A itself.

    Print the smallest index k such that A[k] >= T. Because the predicate is
    defined by minimality there is at most one such index, and because T occurs
    in A at least one exists; both facts are formally proven for this instance
    with the Z3 SMT solver.
    """
)

_EQUILIBRIUM_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    array = data["array"]
    total = sum(array)
    prefix = 0
    answer = -1
    for index, value in enumerate(array):
        suffix = total - prefix - value
        if prefix == suffix:
            answer = index
            break
        prefix += value
    print(answer)
    """
)

_MONOTONIC_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    array = data["array"]
    threshold = data["threshold"]
    answer = -1
    for index, value in enumerate(array):
        if value >= threshold:
            answer = index
            break
    print(answer)
    """
)


@register
class ArrayInvariantsGenerator(BaseGenerator):
    """Generate bounded-array problems whose answers are proven unique by Z3."""

    domain: ClassVar[str] = "arrays"
    name: ClassVar[str] = "array_invariants"

    TIER_LENGTHS: ClassVar[dict[DifficultyLevel, tuple[int, int]]] = {
        DifficultyLevel.EASY: (3, 5),
        DifficultyLevel.MEDIUM: (5, 12),
        DifficultyLevel.HARD: (10, 14),
        DifficultyLevel.EXTREME: (15, 24),
    }

    def __init__(
        self,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        max_value: int = 9,
        difficulty: str | DifficultyLevel = DifficultyLevel.MEDIUM,
        variants: Sequence[str | ArrayVariant] | None = None,
        verifier: Z3Verifier | None = None,
        timeout_ms: int = Z3Verifier.DEFAULT_TIMEOUT_MS,
    ) -> None:
        self.difficulty = DifficultyLevel.from_value(difficulty)
        tier_min, tier_max = self.TIER_LENGTHS[self.difficulty]
        min_length = tier_min if min_length is None else min_length
        max_length = tier_max if max_length is None else max_length
        if min_length < 3:
            raise ValueError(f"min_length must be >= 3, got {min_length}")
        if max_length < min_length:
            raise ValueError(f"max_length ({max_length}) must be >= min_length ({min_length})")
        if max_length > 64:
            raise ValueError(f"max_length must be <= 64, got {max_length}")
        if max_value < 2:
            raise ValueError(f"max_value must be >= 2, got {max_value}")
        self.min_length = min_length
        self.max_length = max_length
        self.max_value = max_value
        if variants is None:
            self.variants: tuple[ArrayVariant, ...] = tuple(ArrayVariant)
        else:
            try:
                self.variants = tuple(ArrayVariant(variant) for variant in variants)
            except ValueError as error:
                raise ValueError(f"unknown arrays variant: {error}") from None
        if not self.variants:
            raise ValueError("at least one variant must be enabled")
        self.verifier = verifier if verifier is not None else Z3Verifier(timeout_ms=timeout_ms)

    def generate(self, seed: int) -> VerifiedProblem:
        """Generate one verified problem; see :meth:`BaseGenerator.generate`."""
        rng = random.Random(seed)
        variant = self.variants[rng.randrange(len(self.variants))]

        if variant is ArrayVariant.EQUILIBRIUM_INDEX:
            instance = self._build_equilibrium_instance(rng)
        else:
            instance = self._build_monotonic_instance(rng)

        outcome = self.verifier.find_unique_solution(instance.constraints, [instance.answer_var])
        verification = outcome.result
        if verification.status != "sat":
            raise GenerationError(
                f"{variant.value}: existence check failed "
                f"(status={verification.status}, message={verification.message})"
            )
        if verification.unique is not True or outcome.witness is None:
            raise GenerationError(
                f"{variant.value}: uniqueness proof failed "
                f"(unique={verification.unique}, message={verification.message})"
            )

        proven_answer = outcome.witness[str(instance.answer_var)]
        if proven_answer != instance.expected_answer:
            raise GenerationError(
                f"{variant.value}: Z3 witness {proven_answer} disagrees with "
                f"oracle answer {instance.expected_answer}"
            )

        return self._assemble_problem(seed=seed, instance=instance, verification=verification)

    # ------------------------------------------------------------------ #
    # Instance construction                                              #
    # ------------------------------------------------------------------ #

    def _build_equilibrium_instance(self, rng: random.Random) -> _Instance:
        array, pivot_index = self._sample_equilibrium_array(rng)
        oracle = equilibrium_indices(array)
        if oracle != [pivot_index]:
            raise GenerationError(
                f"constructed array {array} has equilibria {oracle}, expected [{pivot_index}]"
            )
        constraints, answer_var = equilibrium_encoding(array)

        n = len(array)
        return _Instance(
            variant=ArrayVariant.EQUILIBRIUM_INDEX,
            array=array,
            expected_answer=pivot_index,
            answer_var=answer_var,
            constraints=constraints,
            title=f"Unique Equilibrium Index (n={n})",
            statement=_EQUILIBRIUM_STATEMENT.format(n=n, vmax=self.max_value),
            input_payload={"array": list(array)},
            extra_metadata={
                "variant": ArrayVariant.EQUILIBRIUM_INDEX.value,
                "array": list(array),
                "pivot": pivot_index,
                "min_value": 1,
            },
        )

    def _build_monotonic_instance(self, rng: random.Random) -> _Instance:
        array = self._sample_monotonic_array(rng)
        split_choice = rng.randrange(len(array))
        threshold = array[split_choice]
        oracle = first_index_ge(array, threshold)
        if oracle is None:
            raise GenerationError("oracle could not locate a monotonic split point")

        constraints, answer_var = monotonic_split_encoding(array, threshold)
        n = len(array)
        low_bound = min(array)
        return _Instance(
            variant=ArrayVariant.MONOTONIC_SPLIT,
            array=array,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=f"Bounded Monotonic Split (n={n}, T={threshold})",
            statement=_MONOTONIC_STATEMENT.format(n=n, low=low_bound, vmax=self.max_value),
            input_payload={"array": list(array), "threshold": threshold},
            extra_metadata={
                "variant": ArrayVariant.MONOTONIC_SPLIT.value,
                "array": list(array),
                "threshold": threshold,
                "min_value": low_bound,
            },
        )

    def _sample_equilibrium_array(self, rng: random.Random) -> tuple[list[int], int]:
        """Construct a strictly positive array with exactly one equilibrium index.

        A pivot position is chosen; the left side is sampled freely and the
        right side is completed so its sum matches the left. Strict positivity
        implies at most one equilibrium can exist, so the pivot is provably the
        only one (Z3 still verifies this independently).
        """
        vmax = self.max_value
        for _attempt in range(_MAX_CONSTRUCTION_ATTEMPTS):
            n = rng.randint(self.min_length, self.max_length)
            pivot_index = rng.randint(1, n - 2)
            left = [rng.randint(1, vmax) for _ in range(pivot_index)]
            right_length = n - 1 - pivot_index
            target = sum(left)
            if not right_length <= target <= right_length * vmax:
                continue
            right = [1] * right_length
            remaining = target - right_length
            while remaining > 0:
                eligible = [position for position, value in enumerate(right) if value < vmax]
                right[rng.choice(eligible)] += 1
                remaining -= 1
            pivot_value = rng.randint(1, vmax)
            array = [*left, pivot_value, *right]
            return array, pivot_index
        raise GenerationError(
            "could not construct an equilibrium instance within "
            f"{_MAX_CONSTRUCTION_ATTEMPTS} attempts"
        )

    def _sample_monotonic_array(self, rng: random.Random) -> list[int]:
        """Sample a bounded, gently increasing (non-decreasing) integer array."""
        vmax = self.max_value
        n = rng.randint(self.min_length, self.max_length)
        current = rng.randint(0, min(vmax, 2))
        array = [current]
        while len(array) < n:
            headroom = vmax - current
            step = rng.randint(0, min(headroom, 2))
            current += step
            array.append(current)
        return array

    # ------------------------------------------------------------------ #
    # Assembly                                                           #
    # ------------------------------------------------------------------ #

    def _assemble_problem(
        self,
        *,
        seed: int,
        instance: _Instance,
        verification: VerificationResult,
    ) -> VerifiedProblem:
        n = len(instance.array)
        difficulty = self.difficulty
        digest_source = (
            f"{self.name}|{instance.variant.value}|{instance.array}|"
            f"{instance.expected_answer}|seed={seed}"
        )
        digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:16]
        problem_id = f"{self.domain}-{instance.variant.value}-{digest}"
        test_case_id = f"{problem_id}-t000"
        low_bound = int(instance.extra_metadata["min_value"])

        if instance.variant is ArrayVariant.EQUILIBRIUM_INDEX:
            bounds_expression = f"forall i in [0, {n}): {low_bound} <= A[i] <= {self.max_value}"
            uniqueness_expression = (
                f"forall i, j in [0, {n}): equilibrium(i) & equilibrium(j) -> i == j"
            )
            output_schema: dict[str, Any] = {
                "type": "integer",
                "minimum": 0,
                "maximum": n - 1,
                "description": "the unique equilibrium index",
            }
            reference = _EQUILIBRIUM_REFERENCE
        else:
            bounds_expression = f"forall i in [0, {n}): {low_bound} <= A[i] <= {self.max_value}"
            uniqueness_expression = f"forall i, j in [0, {n}): first_ge(i) & first_ge(j) -> i == j"
            output_schema = {
                "type": "integer",
                "minimum": 0,
                "maximum": n - 1,
                "description": "the smallest index whose value reaches the threshold",
            }
            reference = _MONOTONIC_REFERENCE

        constraints = [
            Constraint(
                name="value_bounds",
                expression=bounds_expression,
                description=("Every array element lies inside the declared inclusive range."),
            ),
            Constraint(
                name="solution_existence",
                expression=_sexpr(And(*instance.constraints)),
                description=(
                    "The declarative encoding of the task over the concrete array; "
                    "Z3 reports this system satisfiable, so an answer exists."
                ),
            ),
            Constraint(
                name="solution_uniqueness",
                expression=uniqueness_expression,
                description=(
                    "Proven by Z3 model exclusion: blocking the witness model makes "
                    "the system unsatisfiable."
                ),
            ),
        ]

        spec = ProblemSpec(
            id=problem_id,
            domain=self.domain,
            variant=instance.variant.value,
            title=instance.title,
            statement=instance.statement,
            difficulty=difficulty,
            constraints=constraints,
            input_schema=self._input_schema(instance),
            output_schema=output_schema,
            reference_solution=reference,
            metadata={
                "seed": seed,
                "generator": self.name,
                "difficulty": difficulty.value,
                "length": n,
                "max_value": self.max_value,
                "answer": instance.expected_answer,
                **instance.extra_metadata,
            },
        )
        test_case = TestCase(
            id=test_case_id,
            problem_id=problem_id,
            input=dict(instance.input_payload),
            expected_output=instance.expected_answer,
            explanation=(
                "Canonical verified instance: Z3 proved satisfiability and blocked "
                f"{verification.models_blocked} model(s) to establish uniqueness."
            ),
        )
        return VerifiedProblem(spec=spec, test_cases=[test_case], verification=verification)

    def _input_schema(self, instance: _Instance) -> dict[str, Any]:
        n = len(instance.array)
        items: dict[str, Any] = {
            "type": "integer",
            "minimum": int(instance.extra_metadata["min_value"]),
            "maximum": self.max_value,
        }
        properties: dict[str, Any] = {
            "array": {"type": "array", "items": items, "minItems": n, "maxItems": n}
        }
        required = ["array"]
        if instance.variant is ArrayVariant.MONOTONIC_SPLIT:
            properties["threshold"] = {
                "type": "integer",
                "minimum": int(instance.extra_metadata["min_value"]),
                "maximum": self.max_value,
            }
            required.append("threshold")
        return {
            "type": "object",
            "required": required,
            "properties": properties,
            "additionalProperties": False,
        }


def _sexpr(expr: Any, limit: int = _SEXPR_LIMIT) -> str:
    text = expr.sexpr()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


__all__ = [
    "ArrayInvariantsGenerator",
    "ArrayVariant",
    "equilibrium_encoding",
    "equilibrium_indices",
    "first_index_ge",
    "monotonic_split_encoding",
    "rebuild_constraints",
]
