"""Procedural generator for DFA invariant problems with Z3-proven unique answers.

Two variants are produced by this generator:

``dfa_string_acceptance``
    Count how many distinct binary strings of an exact length drive a DFA
    from its start state into an accepting state. The count is encoded as a
    layer-by-layer dynamic program over integer variables whose flow
    conservation equations pin a single fixpoint.

``dfa_product_reachability``
    Explore the synchronous product of two DFAs that recognize the same
    language (the second automaton is an isomorphic relabelling of the first,
    possibly padded with unreachable states -- equivalence holds by
    construction). The answer counts state pairs reachable from the paired
    start states; membership booleans are characterized exactly as in the
    graph reachability encoding.

For every instance, Z3 proves satisfiability of the encoding and uniqueness
of the answer variable by model exclusion; brute-force oracles must agree
with the Z3 witness before the problem is emitted.
"""

from __future__ import annotations

import hashlib
import random
import textwrap
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, ClassVar, NamedTuple

from z3 import And, Bool, BoolVal, If, Implies, Int, IntNumRef, Or, Sum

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

_ALPHABET_SIZE = 2


class AutomataVariant(StrEnum):
    """Supported procedural variants of the automata domain."""

    DFA_STRING_ACCEPTANCE = "dfa_string_acceptance"
    DFA_PRODUCT_REACHABILITY = "dfa_product_reachability"


# --------------------------------------------------------------------- #
# Brute-force oracles                                                   #
# --------------------------------------------------------------------- #


def count_accepted_strings(
    transitions: Sequence[Sequence[int]],
    start: int,
    accepting: Sequence[bool],
    length: int,
) -> int:
    """Oracle: number of length-``length`` strings ending in an accepting state."""
    counts = [0] * len(transitions)
    counts[start] = 1
    for _round in range(length):
        nxt = [0] * len(transitions)
        for state, amount in enumerate(counts):
            if amount:
                for symbol in range(_ALPHABET_SIZE):
                    nxt[transitions[state][symbol]] += amount
        counts = nxt
    return sum(count for state, count in enumerate(counts) if accepting[state])


def product_reachable_pairs(
    first_transitions: Sequence[Sequence[int]],
    first_start: int,
    second_transitions: Sequence[Sequence[int]],
    second_start: int,
) -> set[tuple[int, int]]:
    """Oracle: all state pairs reachable in the synchronous product."""
    seen = {(first_start, second_start)}
    frontier = [(first_start, second_start)]
    while frontier:
        left, right = frontier.pop()
        for symbol in range(_ALPHABET_SIZE):
            candidate = (first_transitions[left][symbol], second_transitions[right][symbol])
            if candidate not in seen:
                seen.add(candidate)
                frontier.append(candidate)
    return seen


def reachable_mismatch_states(
    first_transitions: Sequence[Sequence[int]],
    first_accepting: Sequence[bool],
    second_transitions: Sequence[Sequence[int]],
    second_accepting: Sequence[bool],
    first_start: int,
    second_start: int,
) -> int:
    """Oracle: reachable product pairs whose acceptance flags disagree.

    Zero iff the two DFAs recognize the same language.
    """
    pairs = product_reachable_pairs(
        first_transitions, first_start, second_transitions, second_start
    )
    return sum(
        1 for left, right in pairs if bool(first_accepting[left]) != bool(second_accepting[right])
    )


# --------------------------------------------------------------------- #
# Z3 encodings                                                          #
# --------------------------------------------------------------------- #


def dfa_acceptance_encoding(
    transitions: Sequence[Sequence[int]],
    start: int,
    accepting: Sequence[bool],
    length: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode accepted-string counting as a layer DP; returns count var."""
    num_states = len(transitions)
    layer = [[Int(f"count_{t}_{s}") for s in range(num_states)] for t in range(length + 1)]
    constraints: list[ConstraintExpr] = []
    for s in range(num_states):
        constraints.append(layer[0][s] == (1 if s == start else 0))
    for t in range(length):
        for target_state in range(num_states):
            inflow = []
            for prev_state in range(num_states):
                for symbol in range(_ALPHABET_SIZE):
                    if transitions[prev_state][symbol] == target_state:
                        inflow.append(layer[t][prev_state])
            if inflow:
                constraints.append(layer[t + 1][target_state] == Sum(*inflow))
            else:
                constraints.append(layer[t + 1][target_state] == 0)
    accepted_final = [layer[length][s] for s in range(num_states) if accepting[s]]
    answer = Int("accepted_count")
    if accepted_final:
        constraints.append(answer == Sum(*accepted_final))
    else:
        constraints.append(answer == 0)
    return constraints, answer


def dfa_product_encoding(
    first_transitions: Sequence[Sequence[int]],
    first_start: int,
    second_transitions: Sequence[Sequence[int]],
    second_start: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode exact synchronous-product reachability cardinality.

    Boolean variables mark pair membership; integer variables hold the BFS
    depth of each marked pair. Membership requires containment of the start
    pair, closure under both transition functions, and a strict depth chain
    ``d[x] == d[pred] + 1`` from an already-marked predecessor -- the strict
    decrease rules out self-supporting cycles, pinning exactly the reachable
    pair set.
    """
    num_first = len(first_transitions)
    num_second = len(second_transitions)

    predecessors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i in range(num_first):
        for j in range(num_second):
            preds: list[tuple[int, int]] = []
            for p in range(num_first):
                for q in range(num_second):
                    for symbol in range(_ALPHABET_SIZE):
                        if first_transitions[p][symbol] == i and second_transitions[q][symbol] == j:
                            preds.append((p, q))
            predecessors[(i, j)] = preds

    member: dict[tuple[int, int], Any] = {}
    depth: dict[tuple[int, int], IntNumRef] = {}
    for i in range(num_first):
        for j in range(num_second):
            member[(i, j)] = Bool(f"pair_{i}_{j}")
            depth[(i, j)] = Int(f"depth_{i}_{j}")

    start_pair = (first_start, second_start)
    constraints: list[ConstraintExpr] = [
        member[start_pair],
        depth[start_pair] == 0,
    ]
    for i in range(num_first):
        for j in range(num_second):
            for symbol in range(_ALPHABET_SIZE):
                constraints.append(
                    Implies(
                        member[(i, j)],
                        member[(first_transitions[i][symbol], second_transitions[j][symbol])],
                    )
                )
    for pair, preds in predecessors.items():
        if pair == start_pair:
            continue
        chain = [And(member[prev], depth[pair] == depth[prev] + 1) for prev in preds]
        guarded = And(depth[pair] >= 1, Or(*chain)) if chain else BoolVal(False)
        constraints.append(Implies(member[pair], guarded))

    answer = Int("product_pair_count")
    constraints.append(
        answer
        == Sum(*[If(member[(i, j)], 1, 0) for i in range(num_first) for j in range(num_second)])
    )
    return constraints, answer


def rebuild_constraints(metadata: dict[str, Any]) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Rebuild the Z3 encoding stored in a problem's metadata (used by ``verify``)."""
    variant = metadata["variant"]
    if variant == AutomataVariant.DFA_STRING_ACCEPTANCE.value:
        return dfa_acceptance_encoding(
            [[int(x) for x in row] for row in metadata["transitions"]],
            int(metadata["start"]),
            [bool(flag) for flag in metadata["accepting"]],
            int(metadata["length"]),
        )
    if variant == AutomataVariant.DFA_PRODUCT_REACHABILITY.value:
        first = metadata["first"]
        second = metadata["second"]
        return dfa_product_encoding(
            [[int(x) for x in row] for row in first["transitions"]],
            int(first["start"]),
            [[int(x) for x in row] for row in second["transitions"]],
            int(second["start"]),
        )
    raise ValueError(f"unknown automata variant {variant!r}")


class _Instance(NamedTuple):
    """Internal fully-specified instance awaiting verification and assembly."""

    variant: AutomataVariant
    expected_answer: int
    answer_var: IntNumRef
    constraints: list[ConstraintExpr]
    title: str
    statement: str
    input_payload: dict[str, Any]
    extra_metadata: dict[str, Any]
    canonical_key: str


_ACCEPTANCE_STATEMENT = textwrap.dedent(
    """\
    You are given a deterministic finite automaton over the binary alphabet
    {{0, 1}} with {k} states numbered 0 to {k_minus_1}. The row transitions[s]
    contains exactly two entries: the successor state after reading a 0 and the
    successor state after reading a 1, respectively. The automaton starts in
    state {start}.

    Print how many distinct binary strings of length exactly {length} move the
    automaton from its start state to an accepting state. The count is unique;
    it has been formally proven for this instance with the Z3 SMT solver.
    """
)

_PRODUCT_STATEMENT = textwrap.dedent(
    """\
    You are given two deterministic finite automata over the binary alphabet
    {{0, 1}} that recognize the same language (equivalence holds by construction).
    Consider their synchronous product: execution starts from the state pair
    ({first_start}, {second_start}) and every input symbol advances both machines
    simultaneously.

    Print how many distinct state pairs are reachable in this product. The count
    is unique; it has been formally proven for this instance with the Z3 SMT
    solver.
    """
)

_ACCEPTANCE_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    transitions = data["transitions"]
    start = data["start"]
    accepting = data["accepting"]
    length = data["length"]

    size = len(accepting)
    counts = [0] * size
    counts[start] = 1
    steps = 0
    while steps < length:
        nxt = [0] * size
        for state in range(size):
            amount = counts[state]
            if amount != 0:
                for nxt_state in transitions[state]:
                    nxt[nxt_state] += amount
        counts = nxt
        steps += 1
    total = 0
    for state in range(size):
        if accepting[state]:
            total += counts[state]
    print(total)
    """
)

_PRODUCT_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    first = data["first"]
    second = data["second"]

    rows = len(first["accepting"])
    cols = len(second["accepting"])
    seen = [[0] * cols for _ in range(rows)]
    start_left = first["start"]
    start_right = second["start"]
    seen[start_left][start_right] = 1
    stack = [[start_left, start_right]]
    total = 0
    while stack:
        left, right = stack.pop()
        total += 1
        for symbol in range(2):
            nxt_left = first["transitions"][left][symbol]
            nxt_right = second["transitions"][right][symbol]
            if not seen[nxt_left][nxt_right]:
                seen[nxt_left][nxt_right] = 1
                stack.append([nxt_left, nxt_right])
    print(total)
    """
)


@register
class StateMachineGenerator(BaseGenerator):
    """Generate DFA invariant problems whose answers are proven unique by Z3."""

    domain: ClassVar[str] = "automata"
    name: ClassVar[str] = "state_machine"

    TIER_STATE_COUNTS: ClassVar[dict[DifficultyLevel, tuple[int, int]]] = {
        DifficultyLevel.EASY: (2, 3),
        DifficultyLevel.MEDIUM: (3, 5),
        DifficultyLevel.HARD: (4, 6),
        DifficultyLevel.EXTREME: (5, 6),
    }

    TIER_STRING_LENGTHS: ClassVar[dict[DifficultyLevel, tuple[int, int]]] = {
        DifficultyLevel.EASY: (2, 2),
        DifficultyLevel.MEDIUM: (2, 4),
        DifficultyLevel.HARD: (3, 6),
        DifficultyLevel.EXTREME: (5, 9),
    }

    def __init__(
        self,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        max_value: int = 9,
        difficulty: str | DifficultyLevel = DifficultyLevel.MEDIUM,
        variants: Sequence[str | AutomataVariant] | None = None,
        verifier: Z3Verifier | None = None,
        timeout_ms: int = Z3Verifier.DEFAULT_TIMEOUT_MS,
    ) -> None:
        self.difficulty = DifficultyLevel.from_value(difficulty)
        tier_min, tier_max = self.TIER_STATE_COUNTS[self.difficulty]
        min_length = tier_min if min_length is None else min_length
        max_length = tier_max if max_length is None else max_length
        if min_length < 2:
            raise ValueError(f"min_length (state count) must be >= 2, got {min_length}")
        if max_length < min_length:
            raise ValueError(f"max_length ({max_length}) must be >= min_length ({min_length})")
        if max_length > 6:
            raise ValueError(f"max_length (state count) must be <= 6, got {max_length}")
        self.min_states = min_length
        self.max_states = max_length
        self.length_range = self.TIER_STRING_LENGTHS[self.difficulty]
        if variants is None:
            self.variants: tuple[AutomataVariant, ...] = tuple(AutomataVariant)
        else:
            try:
                self.variants = tuple(AutomataVariant(variant) for variant in variants)
            except ValueError as error:
                raise ValueError(f"unknown automata variant: {error}") from None
        if not self.variants:
            raise ValueError("at least one variant must be enabled")
        self.verifier = verifier if verifier is not None else Z3Verifier(timeout_ms=timeout_ms)

    def generate(self, seed: int) -> VerifiedProblem:
        """Generate one verified problem; see :meth:`BaseGenerator.generate`."""
        rng = random.Random(seed)
        variant = self.variants[rng.randrange(len(self.variants))]

        builder = {
            AutomataVariant.DFA_STRING_ACCEPTANCE: self._build_acceptance_instance,
            AutomataVariant.DFA_PRODUCT_REACHABILITY: self._build_product_instance,
        }[variant]
        instance = builder(rng)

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

        proven_answer = next(iter(outcome.witness.values()))
        if proven_answer != instance.expected_answer:
            raise GenerationError(
                f"{variant.value}: Z3 witness {proven_answer} disagrees with "
                f"oracle answer {instance.expected_answer}"
            )

        return self._assemble_problem(seed=seed, instance=instance, verification=verification)

    # ------------------------------------------------------------------ #
    # Instance construction                                              #
    # ------------------------------------------------------------------ #

    def _sample_dfa(self, rng: random.Random) -> tuple[int, list[list[int]]]:
        num_states = rng.randint(self.min_states, self.max_states)
        transitions = [
            [rng.randrange(num_states) for _ in range(_ALPHABET_SIZE)] for _ in range(num_states)
        ]
        return num_states, transitions

    def _layer_distribution(
        self,
        transitions: Sequence[Sequence[int]],
        start: int,
        length: int,
    ) -> list[int]:
        distribution = [0] * len(transitions)
        distribution[start] = 1
        for _round in range(length):
            nxt = [0] * len(transitions)
            for state, amount in enumerate(distribution):
                if amount:
                    for symbol in range(_ALPHABET_SIZE):
                        nxt[transitions[state][symbol]] += amount
            distribution = nxt
        return distribution

    def _build_acceptance_instance(self, rng: random.Random) -> _Instance:
        num_states, transitions = self._sample_dfa(rng)
        start = rng.randrange(num_states)
        length = rng.randint(*self.length_range)
        distribution = self._layer_distribution(transitions, start, length)

        accepting = [False] * num_states
        busiest = max(range(num_states), key=lambda s: distribution[s])
        accepting[busiest] = True
        for state in range(num_states):
            if rng.random() < 0.35:
                accepting[state] = True

        oracle = count_accepted_strings(transitions, start, accepting, length)
        if oracle <= 0:
            raise GenerationError("acceptance count must be positive")
        constraints, answer_var = dfa_acceptance_encoding(transitions, start, accepting, length)

        canonical = f"{transitions}|start={start}|acc={accepting}|L={length}"
        k_minus_1 = num_states - 1
        return _Instance(
            variant=AutomataVariant.DFA_STRING_ACCEPTANCE,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=f"DFA String Acceptance Count (states={num_states}, L={length})",
            statement=_ACCEPTANCE_STATEMENT.format(
                k=num_states, k_minus_1=k_minus_1, start=start, length=length
            ),
            input_payload={
                "transitions": [list(row) for row in transitions],
                "start": start,
                "accepting": list(accepting),
                "length": length,
            },
            extra_metadata={
                "variant": AutomataVariant.DFA_STRING_ACCEPTANCE.value,
                "num_states": num_states,
                "transitions": [list(row) for row in transitions],
                "start": start,
                "accepting": list(accepting),
                "length": length,
            },
            canonical_key=canonical,
        )

    def _build_product_instance(self, rng: random.Random) -> _Instance:
        num_first, first_transitions = self._sample_dfa(rng)
        first_start = rng.randrange(num_first)
        first_accepting = [rng.random() < 0.4 for _ in range(num_first)]

        # The second automaton is a relabelled copy of the first: state i of
        # machine one corresponds to state permutation[i] of machine two.
        permutation = list(range(num_first))
        rng.shuffle(permutation)
        second_transitions = [[0, 0] for _ in range(num_first)]
        second_accepting = [False] * num_first
        for state in range(num_first):
            image = permutation[state]
            for symbol in range(_ALPHABET_SIZE):
                second_transitions[image][symbol] = permutation[first_transitions[state][symbol]]
            second_accepting[image] = first_accepting[state]

        extra_unreachable = rng.randint(0, 2)
        for offset in range(extra_unreachable):
            second_transitions.append([num_first + offset] * _ALPHABET_SIZE)
            second_accepting.append(False)

        second_start = permutation[first_start]

        mismatches = reachable_mismatch_states(
            first_transitions,
            first_accepting,
            second_transitions,
            second_accepting,
            first_start,
            second_start,
        )
        if mismatches != 0:
            raise GenerationError("constructed product pair is not equivalent")

        payload_first = {
            "transitions": [list(row) for row in first_transitions],
            "start": first_start,
            "accepting": list(first_accepting),
        }
        payload_second = {
            "transitions": [list(row) for row in second_transitions],
            "start": second_start,
            "accepting": list(second_accepting),
        }
        oracle = len(
            product_reachable_pairs(
                first_transitions, first_start, second_transitions, second_start
            )
        )
        constraints, answer_var = dfa_product_encoding(
            first_transitions, first_start, second_transitions, second_start
        )

        canonical = f"{first_transitions}|{second_transitions}|{first_start}|{second_start}"
        return _Instance(
            variant=AutomataVariant.DFA_PRODUCT_REACHABILITY,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=(f"DFA Product Reachability ({num_first}x{len(second_transitions)} states)"),
            statement=_PRODUCT_STATEMENT.format(first_start=first_start, second_start=second_start),
            input_payload={"first": payload_first, "second": payload_second},
            extra_metadata={
                "variant": AutomataVariant.DFA_PRODUCT_REACHABILITY.value,
                "num_states": num_first,
                "first": payload_first,
                "second": payload_second,
                "equivalent_by_construction": True,
            },
            canonical_key=canonical,
        )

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
        digest = hashlib.sha256(
            f"{self.name}|{instance.variant.value}|{instance.canonical_key}|seed={seed}".encode()
        ).hexdigest()[:16]
        problem_id = f"{self.domain}-{instance.variant.value}-{digest}"
        test_case_id = f"{problem_id}-t000"
        difficulty = self.difficulty

        reference = {
            AutomataVariant.DFA_STRING_ACCEPTANCE: _ACCEPTANCE_REFERENCE,
            AutomataVariant.DFA_PRODUCT_REACHABILITY: _PRODUCT_REFERENCE,
        }[instance.variant]

        constraints = [
            Constraint(
                name="machine_shape",
                expression=(
                    "the automaton is complete and deterministic over {{0, 1}}: "
                    "each row lists exactly two successor states"
                ),
                description="Transition rows fully define the next-state function.",
            ),
            Constraint(
                name="solution_existence",
                expression=_sexpr(And(*instance.constraints)),
                description=(
                    "The declarative semantics of the task over the concrete machine; "
                    "Z3 reports this system satisfiable."
                ),
            ),
            Constraint(
                name="solution_uniqueness",
                expression="the defining fixpoint admits exactly one value",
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
            output_schema={
                "type": "integer",
                "minimum": 0,
                "description": "the unique verified answer",
            },
            reference_solution=reference,
            metadata={
                "seed": seed,
                "generator": self.name,
                "difficulty": difficulty.value,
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
        schema: dict[str, Any] = {
            "type": "object",
            "required": [],
            "properties": {},
            "additionalProperties": True,
        }
        del instance
        return schema


def _sexpr(expr: Any, limit: int = 600) -> str:
    text = expr.sexpr()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


__all__ = [
    "AutomataVariant",
    "StateMachineGenerator",
    "count_accepted_strings",
    "dfa_acceptance_encoding",
    "dfa_product_encoding",
    "product_reachable_pairs",
    "rebuild_constraints",
    "reachable_mismatch_states",
]
