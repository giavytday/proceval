"""Unit and integration tests for procedural generators, exporter, and sandbox."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from src.core.sandbox import SandboxLimits, run_python
from src.core.schema import VerifiedProblem
from src.exporters.jsonl import export_batch, load_dataset, make_batch
from src.generators import available_domains, create_generator
from src.generators.array_invariants import (
    ArrayInvariantsGenerator,
    ArrayVariant,
    equilibrium_encoding,
    equilibrium_indices,
    first_index_ge,
)
from src.generators.base import GenerationError


def brute_force_equilibrium(values: Sequence[int]) -> list[int]:
    return equilibrium_indices(values)


def brute_force_first_ge(values: Sequence[int], threshold: int) -> int | None:
    return first_index_ge(values, threshold)


@pytest.fixture
def generator() -> ArrayInvariantsGenerator:
    return ArrayInvariantsGenerator()


@pytest.fixture
def equilibrium_generator() -> ArrayInvariantsGenerator:
    return ArrayInvariantsGenerator(variants=["equilibrium_index"])


class TestEquilibriumGeneration:
    def test_generated_problem_passes_formal_verification(
        self, equilibrium_generator: ArrayInvariantsGenerator
    ) -> None:
        problem = equilibrium_generator.generate(42)

        assert problem.verification.status == "sat"
        assert problem.verification.unique is True
        assert problem.verification.duration_ms >= 0.0
        assert problem.spec.domain == "arrays"
        assert problem.spec.variant == "equilibrium_index"

    def test_expected_output_matches_independent_brute_force(
        self, equilibrium_generator: ArrayInvariantsGenerator
    ) -> None:
        problem = equilibrium_generator.generate(7)
        test_case = problem.test_cases[0]
        array = test_case.input["array"]

        equilibria = brute_force_equilibrium(array)
        assert len(equilibria) == 1, "fixture arrays must have exactly one equilibrium"
        assert test_case.expected_output == equilibria[0]
        assert problem.spec.metadata["answer"] == equilibria[0]

    def test_z3_encoding_agrees_with_test_case(
        self, equilibrium_generator: ArrayInvariantsGenerator
    ) -> None:
        problem = equilibrium_generator.generate(101)
        array = problem.test_cases[0].input["array"]
        constraints, answer_var = equilibrium_encoding(array)
        outcome = equilibrium_generator.verifier.find_unique_solution(constraints, [answer_var])
        assert outcome.result.unique is True
        assert outcome.witness is not None
        assert outcome.witness[str(answer_var)] == problem.test_cases[0].expected_output

    def test_array_respects_declared_bounds(self, generator: ArrayInvariantsGenerator) -> None:
        for seed in range(10):
            problem = generator.generate(seed)
            array = problem.test_cases[0].input["array"]
            n = len(array)
            assert 5 <= n <= 12
            if problem.spec.variant == "equilibrium_index":
                assert all(1 <= value <= 9 for value in array)
            else:
                assert all(0 <= value <= 9 for value in array)


class TestMonotonicGeneration:
    def test_generated_problem_passes_formal_verification(
        self, generator: ArrayInvariantsGenerator
    ) -> None:
        gen = ArrayInvariantsGenerator(variants=[ArrayVariant.MONOTONIC_SPLIT])
        problem = gen.generate(13)

        assert problem.verification.status == "sat"
        assert problem.verification.unique is True
        assert problem.spec.variant == "monotonic_split"

    def test_expected_output_matches_independent_brute_force(self) -> None:
        gen = ArrayInvariantsGenerator(variants=["monotonic_split"])
        for seed in range(15):
            problem = gen.generate(seed)
            test_case = problem.test_cases[0]
            array = test_case.input["array"]
            threshold = test_case.input["threshold"]

            assert array == sorted(array), "monotonic instances must be non-decreasing"
            expected = brute_force_first_ge(array, threshold)
            assert expected is not None
            assert test_case.expected_output == expected
            assert threshold in array


class TestBatchBehavior:
    def test_mixed_variants_all_verify_and_cover_both_kinds(
        self, generator: ArrayInvariantsGenerator
    ) -> None:
        seen_variants: set[str] = set()
        for seed in range(20):
            problem = generator.generate(seed)
            seen_variants.add(problem.spec.variant)
            assert problem.verification.status == "sat"
            assert problem.verification.unique is True

            array = problem.test_cases[0].input["array"]
            if problem.spec.variant == "equilibrium_index":
                assert brute_force_equilibrium(array) == [problem.test_cases[0].expected_output]
            else:
                threshold = problem.test_cases[0].input["threshold"]
                assert (
                    brute_force_first_ge(array, threshold) == problem.test_cases[0].expected_output
                )
        assert seen_variants == {"equilibrium_index", "monotonic_split"}

    def test_seeded_generation_is_reproducible(self, generator: ArrayInvariantsGenerator) -> None:
        first = generator.generate(12345)
        second = generator.generate(12345)
        first_dump = first.model_dump(mode="json")
        second_dump = second.model_dump(mode="json")
        for dump in (first_dump, second_dump):
            dump["verification"]["duration_ms"] = 0.0
        assert first_dump == second_dump

    def test_generate_batch_uses_consecutive_seeds(
        self, generator: ArrayInvariantsGenerator
    ) -> None:
        batch = generator.generate_batch(1000, count=4)
        assert len(batch) == 4
        seeds = [problem.spec.metadata["seed"] for problem in batch]
        assert seeds == [1000, 1001, 1002, 1003]

    def test_invalid_configuration_raises(self) -> None:
        with pytest.raises(ValueError):
            ArrayInvariantsGenerator(min_length=2)
        with pytest.raises(ValueError):
            ArrayInvariantsGenerator(min_length=8, max_length=4)
        with pytest.raises(ValueError):
            ArrayInvariantsGenerator(max_value=1)
        with pytest.raises(ValueError):
            ArrayInvariantsGenerator(variants=["nonexistent_variant"])

    def test_generator_rejects_unverifiable_instances(self) -> None:
        class BrokenGenerator(ArrayInvariantsGenerator):
            def _build_equilibrium_instance(self, rng):  # type: ignore[no-untyped-def]
                instance = super()._build_equilibrium_instance(rng)
                wrong_answer = (instance.expected_answer + 1) % len(instance.array)
                return instance._replace(expected_answer=wrong_answer)

        broken = BrokenGenerator(variants=["equilibrium_index"])
        with pytest.raises(GenerationError):
            broken.generate(0)


class TestRegistry:
    def test_arrays_domain_is_registered(self) -> None:
        assert "arrays" in available_domains()

    def test_create_generator_returns_correct_type(self) -> None:
        generator = create_generator("arrays")
        assert isinstance(generator, ArrayInvariantsGenerator)

    def test_unknown_domain_lists_alternatives(self) -> None:
        with pytest.raises(ValueError, match="arrays"):
            create_generator("strings")


class TestJsonlRoundTrip:
    def test_export_then_load_preserves_problems(
        self, generator: ArrayInvariantsGenerator, tmp_path: Path
    ) -> None:
        problems = generator.generate_batch(500, count=3)
        dataset_path = tmp_path / "nested" / "dataset.jsonl"

        exported = export_batch(
            make_batch(
                domain="arrays",
                generator_name=generator.name,
                problems=problems,
                batch_id="batch-xyz",
            ),
            dataset_path,
        )

        assert exported == dataset_path
        lines = dataset_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        for line in lines:
            record = json.loads(line)
            assert record["verification"]["unique"] is True
            assert record["spec"]["domain"] == "arrays"

        loaded = load_dataset(dataset_path)
        assert loaded == problems


class TestSandboxIntegration:
    def test_reference_solution_solves_verified_test_case(
        self, generator: ArrayInvariantsGenerator
    ) -> None:
        problems: list[VerifiedProblem] = [
            generator.generate(11),
            ArrayInvariantsGenerator(variants=["monotonic_split"]).generate(12),
        ]
        for problem in problems:
            test_case = problem.test_cases[0]
            result = asyncio.run(
                run_python(
                    problem.spec.reference_solution,
                    stdin_data=json.dumps(test_case.input),
                    limits=SandboxLimits(cpu_seconds=5.0),
                )
            )
            assert result.ok, f"sandbox run failed: {result.stderr}"
            assert int(result.stdout.strip()) == test_case.expected_output
