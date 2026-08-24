"""Unit tests for the DAG invariant generator."""

from __future__ import annotations

import asyncio
import heapq
import json

import pytest

from src.core.sandbox import SandboxLimits, run_python
from src.generators import available_domains, create_generator
from src.generators.graph_invariants import (
    GraphInvariantsGenerator,
    GraphVariant,
    rebuild_constraints,
)


def brute_reachable_count(n: int, adjacency: list[list[int]], source: int) -> int:
    seen = {source}
    stack = [source]
    while stack:
        vertex = stack.pop()
        for nxt in adjacency[vertex]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)


def brute_shortest_distance(n: int, edges: list[list[int]], source: int, target: int) -> int | None:
    distances = [None] * n
    distances[source] = 0
    for _ in range(n):
        for u, v, w in edges:
            if distances[u] is not None:
                candidate = distances[u] + w
                if distances[v] is None or candidate < distances[v]:
                    distances[v] = candidate
    return distances[target]


def brute_topo_position(n: int, edges: list[list[int]], target: int) -> int:
    indegree = [0] * n
    successors: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        successors[u].append(v)
        indegree[v] += 1
    heap = [v for v in range(n) if indegree[v] == 0]
    heapq.heapify(heap)
    for round_index in range(n):
        current = heapq.heappop(heap)
        if current == target:
            return round_index
        for nxt in successors[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, nxt)
    raise AssertionError("target never removed")


@pytest.fixture
def generator() -> GraphInvariantsGenerator:
    return GraphInvariantsGenerator()


class TestGenerationAndVerification:
    def test_all_variants_produce_verified_unique_answers(self) -> None:
        gen = GraphInvariantsGenerator(min_length=3, max_length=5)
        seen_variants: set[str] = set()
        for seed in range(15):
            problem = gen.generate(seed)
            seen_variants.add(problem.spec.variant)
            assert problem.verification.status == "sat"
            assert problem.verification.unique is True
            expected = problem.test_cases[0].expected_output
            assert problem.spec.metadata["answer"] == expected
        assert seen_variants == {variant.value for variant in GraphVariant}

    def test_reachability_matches_independent_oracle(self) -> None:
        gen = GraphInvariantsGenerator(variants=["dag_reachability"])
        for seed in range(8):
            problem = gen.generate(seed)
            payload = problem.test_cases[0].input
            count = brute_reachable_count(
                payload["num_vertices"], payload["adjacency"], payload["source"]
            )
            assert problem.test_cases[0].expected_output == count

    def test_shortest_path_matches_independent_oracle(self) -> None:
        gen = GraphInvariantsGenerator(variants=[GraphVariant.DAG_SHORTEST_PATH])
        for seed in range(8):
            problem = gen.generate(seed)
            payload = problem.test_cases[0].input
            distance = brute_shortest_distance(
                payload["num_vertices"], payload["edges"], payload["source"], payload["target"]
            )
            assert distance is not None
            assert problem.test_cases[0].expected_output == distance

    def test_topological_position_matches_independent_oracle(self) -> None:
        gen = GraphInvariantsGenerator(variants=["dag_topological_position"])
        for seed in range(8):
            problem = gen.generate(seed)
            payload = problem.test_cases[0].input
            position = brute_topo_position(
                payload["num_vertices"], payload["edges"], payload["target_vertex"]
            )
            assert problem.test_cases[0].expected_output == position


class TestEncodingsRoundTrip:
    def test_metadata_rebuild_reproves_uniqueness(
        self, generator: GraphInvariantsGenerator
    ) -> None:
        for seed in (1, 2, 3):
            problem = generator.generate(seed)
            constraints, answer_var = rebuild_constraints(problem.spec.metadata)
            outcome = generator.verifier.find_unique_solution(constraints, [answer_var])
            assert outcome.result.status == "sat"
            assert outcome.result.unique is True
            assert outcome.witness is not None
            witness_value = next(iter(outcome.witness.values()))
            assert witness_value == problem.test_cases[0].expected_output

    def test_graph_inputs_are_wellformed(self) -> None:
        gen = GraphInvariantsGenerator(variants=list(GraphVariant))
        for seed in range(10):
            problem = gen.generate(seed)
            metadata = problem.spec.metadata
            n = metadata["num_vertices"]
            assert 4 <= n <= 7
            edge_lists = metadata.get("weighted_edges") or metadata.get("edges") or []
            for edge in edge_lists:
                u, v = edge[0], edge[1]
                assert 0 <= u < v < n


class TestRegistryAndConfig:
    def test_graphs_domain_registered(self) -> None:
        assert "graphs" in available_domains()
        assert isinstance(create_generator("graphs"), GraphInvariantsGenerator)

    def test_invalid_configuration_raises(self) -> None:
        with pytest.raises(ValueError):
            GraphInvariantsGenerator(min_length=2)
        with pytest.raises(ValueError):
            GraphInvariantsGenerator(max_length=9)
        with pytest.raises(ValueError):
            GraphInvariantsGenerator(max_value=1)
        with pytest.raises(ValueError):
            GraphInvariantsGenerator(variants=["nonexistent"])
        with pytest.raises(ValueError):
            GraphInvariantsGenerator(min_length=6, max_length=4)


class TestReferenceSolutionIntegration:
    def test_reference_solution_solves_each_variant(self) -> None:
        gen = GraphInvariantsGenerator(min_length=3, max_length=5)
        seen: set[str] = set()
        for seed in range(6):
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
        assert len(seen) == 3


class TestReproducibility:
    def test_seeded_generation_is_deterministic(self) -> None:
        gen = GraphInvariantsGenerator()
        first = gen.generate(777)
        second = gen.generate(777)
        first_dump = first.model_dump(mode="json")
        second_dump = second.model_dump(mode="json")
        for dump in (first_dump, second_dump):
            dump["verification"]["duration_ms"] = 0.0
        assert first_dump == second_dump
