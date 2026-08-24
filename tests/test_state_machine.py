"""Unit tests for the DFA (automata) invariant generator."""

from __future__ import annotations

import asyncio
import itertools
import json

import pytest

from src.core.sandbox import SandboxLimits, run_python
from src.generators import available_domains, create_generator
from src.generators.state_machine import (
    AutomataVariant,
    StateMachineGenerator,
    rebuild_constraints,
)


def brute_force_accepted_count(
    transitions: list[list[int]], start: int, accepting: list[bool], length: int
) -> int:
    """Enumerate all 2**length binary strings and simulate the DFA."""
    accepted = 0
    for symbols in itertools.product((0, 1), repeat=length):
        state = start
        for symbol in symbols:
            state = transitions[state][symbol]
        if accepting[state]:
            accepted += 1
    return accepted


def brute_force_product_pairs(first: dict, second: dict) -> set[tuple[int, int]]:
    seen = {(first["start"], second["start"])}
    stack = [(first["start"], second["start"])]
    while stack:
        left, right = stack.pop()
        for symbol in range(2):
            candidate = (first["transitions"][left][symbol], second["transitions"][right][symbol])
            if candidate not in seen:
                seen.add(candidate)
                stack.append(candidate)
    return seen


@pytest.fixture
def small_generator() -> StateMachineGenerator:
    return StateMachineGenerator(min_length=2, max_length=3, max_value=3)


class TestAcceptanceVariant:
    def test_count_matches_exhaustive_enumeration(
        self, small_generator: StateMachineGenerator
    ) -> None:
        gen = StateMachineGenerator(
            min_length=2, max_length=3, max_value=3, variants=["dfa_string_acceptance"]
        )
        del small_generator
        for seed in range(6):
            problem = gen.generate(seed)
            payload = problem.test_cases[0].input
            expected = brute_force_accepted_count(
                payload["transitions"], payload["start"], payload["accepting"], payload["length"]
            )
            assert problem.test_cases[0].expected_output == expected
            assert expected >= 1

    def test_layer_dp_is_verified_unique(self) -> None:
        gen = StateMachineGenerator(variants=["dfa_string_acceptance"])
        problem = gen.generate(5)
        assert problem.verification.status == "sat"
        assert problem.verification.unique is True
        assert problem.spec.variant == "dfa_string_acceptance"


class TestProductVariant:
    def test_pair_count_matches_bfs_oracle(self) -> None:
        gen = StateMachineGenerator(variants=[AutomataVariant.DFA_PRODUCT_REACHABILITY])
        for seed in range(6):
            problem = gen.generate(seed)
            payload = problem.test_cases[0].input
            pairs = brute_force_product_pairs(payload["first"], payload["second"])
            assert problem.test_cases[0].expected_output == len(pairs)

    def test_constructed_machines_are_equivalent(self) -> None:
        gen = StateMachineGenerator(variants=["dfa_product_reachability"])
        for seed in range(6):
            problem = gen.generate(seed)
            metadata = problem.spec.metadata
            first, second = metadata["first"], metadata["second"]

            mismatch_states: set[tuple[int, int]] = set()
            pairs = brute_force_product_pairs(first, second)
            for left, right in pairs:
                if bool(first["accepting"][left]) != bool(second["accepting"][right]):
                    mismatch_states.add((left, right))
            assert not mismatch_states, f"seed {seed}: machines are not equivalent"
            assert metadata["equivalent_by_construction"] is True


class TestVerificationAndRoundTrip:
    def test_all_variants_verified_unique(self) -> None:
        gen = StateMachineGenerator(min_length=2, max_length=4)
        seen_variants: set[str] = set()
        for seed in range(12):
            problem = gen.generate(seed)
            seen_variants.add(problem.spec.variant)
            assert problem.verification.status == "sat"
            assert problem.verification.unique is True
        assert seen_variants == {variant.value for variant in AutomataVariant}

    def test_metadata_rebuild_reproves_uniqueness(self) -> None:
        gen = StateMachineGenerator(min_length=2, max_length=4)
        for seed in (1, 2, 3):
            problem = gen.generate(seed)
            constraints, answer_var = rebuild_constraints(problem.spec.metadata)
            outcome = gen.verifier.find_unique_solution(constraints, [answer_var])
            assert outcome.result.unique is True
            assert outcome.witness is not None
            witness_value = next(iter(outcome.witness.values()))
            assert witness_value == problem.test_cases[0].expected_output


class TestRegistryConfigReproducibility:
    def test_automata_domain_registered(self) -> None:
        assert "automata" in available_domains()
        generator = create_generator("automata")
        assert isinstance(generator, StateMachineGenerator)

    def test_invalid_configuration_raises(self) -> None:
        with pytest.raises(ValueError):
            StateMachineGenerator(min_length=1)
        with pytest.raises(ValueError):
            StateMachineGenerator(max_length=7)
        with pytest.raises(ValueError):
            StateMachineGenerator(min_length=5, max_length=3)
        with pytest.raises(ValueError):
            StateMachineGenerator(variants=["bogus_variant"])

    def test_seeded_generation_is_deterministic(self) -> None:
        gen = StateMachineGenerator()
        first_dump = gen.generate(999).model_dump(mode="json")
        second_dump = gen.generate(999).model_dump(mode="json")
        for dump in (first_dump, second_dump):
            dump["verification"]["duration_ms"] = 0.0
        assert first_dump == second_dump

    def test_reference_solution_solves_each_variant(self) -> None:
        gen = StateMachineGenerator(min_length=2, max_length=4)
        seen: set[str] = set()
        for seed in range(4):
            problem = gen.generate(seed)
            seen.add(problem.spec.variant)
            result = asyncio.run(
                run_python(
                    problem.spec.reference_solution,
                    stdin_data=json.dumps(problem.test_cases[0].input),
                    limits=SandboxLimits(cpu_seconds=2.0),
                )
            )
            assert result.ok, f"reference failed on seed {seed}: {result.stderr}"
            assert int(result.stdout.strip()) == problem.test_cases[0].expected_output
