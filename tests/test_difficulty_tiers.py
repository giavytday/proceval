"""Unit tests for parameterized difficulty scaling across all generator domains."""

from __future__ import annotations

import pytest

from src.core.schema import DifficultyLevel
from src.generators.array_invariants import ArrayInvariantsGenerator
from src.generators.graph_invariants import GraphInvariantsGenerator
from src.generators.state_machine import StateMachineGenerator

ALL_TIERS = list(DifficultyLevel)


class TestTierRanges:
    def test_tier_ranges_are_monotonically_nested(self) -> None:
        size_tables = [
            ("ArrayInvariantsGenerator", ArrayInvariantsGenerator.TIER_LENGTHS),
            ("GraphInvariantsGenerator", GraphInvariantsGenerator.TIER_VERTEX_COUNTS),
            ("StateMachineGenerator", StateMachineGenerator.TIER_STATE_COUNTS),
        ]
        for name, table in size_tables:
            for lower, higher in zip(ALL_TIERS[:-1], ALL_TIERS[1:], strict=True):
                assert table[higher][0] >= table[lower][0], name
                assert table[higher][1] >= table[lower][1], name

    def test_state_machine_string_lengths_scale(self) -> None:
        table = StateMachineGenerator.TIER_STRING_LENGTHS
        for lower, higher in zip(ALL_TIERS[:-1], ALL_TIERS[1:], strict=True):
            assert table[higher][1] >= table[lower][1]

    def test_graph_density_scales_with_tier(self) -> None:
        densities = [GraphInvariantsGenerator(difficulty=tier).edge_density for tier in ALL_TIERS]
        assert densities == sorted(densities)


class TestTierGeneration:
    def test_array_hard_tier_produces_larger_verified_instances(self) -> None:
        gen = ArrayInvariantsGenerator(difficulty="hard", variants=["equilibrium_index"])
        for seed in range(4):
            problem = gen.generate(seed)
            array = problem.test_cases[0].input["array"]
            tier_min, tier_max = ArrayInvariantsGenerator.TIER_LENGTHS[DifficultyLevel.HARD]
            assert tier_min <= len(array) <= tier_max
            assert problem.verification.status == "sat"
            assert problem.verification.unique is True
            assert problem.spec.difficulty is DifficultyLevel.HARD

    def test_array_extreme_tier_verifies(self) -> None:
        gen = ArrayInvariantsGenerator(difficulty=DifficultyLevel.EXTREME)
        for seed in range(3):
            problem = gen.generate(seed)
            assert problem.verification.status == "sat"
            assert problem.verification.unique is True
            assert len(problem.test_cases[0].input["array"]) >= 15
            assert problem.spec.difficulty is DifficultyLevel.EXTREME

    def test_graph_medium_tier_bounds_vertices(self) -> None:
        gen = GraphInvariantsGenerator(difficulty="medium")
        for seed in range(5):
            problem = gen.generate(seed)
            n = problem.spec.metadata["num_vertices"]
            tier_min, tier_max = GraphInvariantsGenerator.TIER_VERTEX_COUNTS[DifficultyLevel.MEDIUM]
            assert tier_min <= n <= tier_max
            assert problem.spec.difficulty.value == "medium"

    def test_automata_extreme_tier_scales_string_length(self) -> None:
        gen = StateMachineGenerator(difficulty="extreme", variants=["dfa_string_acceptance"])
        for seed in range(3):
            problem = gen.generate(seed)
            length = problem.test_cases[0].input["length"]
            tier_min, tier_max = StateMachineGenerator.TIER_STRING_LENGTHS[DifficultyLevel.EXTREME]
            assert tier_min <= length <= tier_max
            assert problem.verification.unique is True


class TestExplicitOverrides:
    def test_explicit_sizes_override_tier_ranges(self) -> None:
        gen = ArrayInvariantsGenerator(min_length=3, max_length=5, difficulty="extreme")
        assert (gen.min_length, gen.max_length) == (3, 5)
        problem = gen.generate(0)
        assert problem.spec.difficulty is DifficultyLevel.EXTREME
        assert len(problem.test_cases[0].input["array"]) <= 5

    def test_default_difficulty_is_medium_and_matches_legacy_defaults(self) -> None:
        arrays = ArrayInvariantsGenerator()
        graphs = GraphInvariantsGenerator()
        automata = StateMachineGenerator()
        assert arrays.difficulty is DifficultyLevel.MEDIUM
        assert (arrays.min_length, arrays.max_length) == (5, 12)
        assert (graphs.min_vertices, graphs.max_vertices) == (4, 7)
        assert (automata.min_states, automata.max_states) == (3, 5)

    def test_invalid_tier_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown difficulty"):
            ArrayInvariantsGenerator(difficulty="impossible")

    def test_metadata_records_the_tier(self) -> None:
        problem = GraphInvariantsGenerator(difficulty="hard").generate(3)
        assert problem.spec.metadata["difficulty"] == "hard"
