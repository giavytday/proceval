"""Procedural generator for DAG invariant problems with Z3-proven unique answers.

Three variants are produced by this generator:

``dag_reachability``
    Count the vertices reachable from a source vertex. The answer is encoded
    as the exact cardinality of a set that contains the source, is closed
    under outgoing edges, and whose every other member has an in-edge from a
    member -- a characterization whose unique fixpoint is precisely the
    reachable set (a descent argument rules out strictly larger sets).

``dag_shortest_path``
    Minimum total edge weight from ``source`` to ``target``. Distances are
    encoded as integer variables pinned to the minimum over incoming edges,
    whose unique fixpoint on a DAG is the true shortest-path distance.

``dag_topological_position``
    Run Kahn's algorithm with lexicographic tie-breaking (always remove the
    smallest-labelled ready vertex) and report the removal round of a target
    vertex. The greedy order is encoded via ordering variables plus explicit
    minimality implications, which pin a single valid schedule.

For every instance, Z3 proves satisfiability of the encoding and uniqueness
of the answer variable by model exclusion; a brute-force oracle must agree
with the Z3 witness before the problem is emitted.
"""

from __future__ import annotations

import hashlib
import random
import textwrap
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, ClassVar, NamedTuple

from z3 import And, Bool, BoolVal, Distinct, If, Implies, Int, IntNumRef, IntVal, Or, Sum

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

_MAX_CONSTRUCTION_ATTEMPTS = 256
_SEXPR_LIMIT = 600


class GraphVariant(StrEnum):
    """Supported procedural variants of the graphs domain."""

    DAG_REACHABILITY = "dag_reachability"
    DAG_SHORTEST_PATH = "dag_shortest_path"
    DAG_TOPOLOGICAL_POSITION = "dag_topological_position"


# --------------------------------------------------------------------- #
# Brute-force oracles                                                   #
# --------------------------------------------------------------------- #


def reachable_set(num_vertices: int, adjacency: Sequence[Sequence[int]], source: int) -> set[int]:
    """Oracle: all vertices reachable from ``source`` (source included)."""
    seen = {source}
    frontier = [source]
    while frontier:
        vertex = frontier.pop()
        for successor in adjacency[vertex]:
            if successor not in seen:
                seen.add(successor)
                frontier.append(successor)
    return seen


def shortest_distance(
    num_vertices: int,
    weighted_edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> int | None:
    """Oracle: minimum-weight path distance on a DAG with edges ``u < v``."""
    infinity = float("inf")
    dist = [infinity] * num_vertices
    dist[source] = 0
    for u, v, w in sorted(weighted_edges):
        if dist[u] != infinity and dist[u] + w < dist[v]:
            dist[v] = dist[u] + w
    result = dist[target]
    return None if result == infinity else int(result)


def greedy_topological_order(
    num_vertices: int,
    edges: Sequence[tuple[int, int]],
) -> list[int]:
    """Oracle: Kahn's algorithm removing the smallest-labelled ready vertex."""
    indegree = [0] * num_vertices
    successors: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in edges:
        successors[u].append(v)
        indegree[v] += 1
    ready = sorted(v for v in range(num_vertices) if indegree[v] == 0)
    order: list[int] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for v in successors[current]:
            indegree[v] -= 1
            if indegree[v] == 0:
                ready.append(v)
                ready.sort()
    return order


# --------------------------------------------------------------------- #
# Z3 encodings                                                          #
# --------------------------------------------------------------------- #


def reachability_encoding(
    num_vertices: int,
    adjacency: Sequence[Sequence[int]],
    source: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode exact reachable-set cardinality; returns constraints + count var.

    Boolean variables mark set membership. The constraints force the marked
    set to contain the source, be closed under successors, and give every
    other member an in-edge from a member -- together these pin exactly one
    set: the reachable set.
    """
    predecessors: list[list[int]] = [[] for _ in range(num_vertices)]
    for u in range(num_vertices):
        for v in adjacency[u]:
            predecessors[v].append(u)

    member = [Bool(f"member_{i}") for i in range(num_vertices)]
    constraints: list[ConstraintExpr] = [member[source]]

    for u in range(num_vertices):
        for v in adjacency[u]:
            constraints.append(Implies(member[u], member[v]))

    for x in range(num_vertices):
        if x == source:
            continue
        support = Or(*[member[p] for p in predecessors[x]]) if predecessors[x] else BoolVal(False)
        constraints.append(Implies(member[x], support))

    answer = Int("reachable_count")
    constraints.append(answer == Sum(*[If(member[i], 1, 0) for i in range(num_vertices)]))
    return constraints, answer


def shortest_path_encoding(
    num_vertices: int,
    weighted_edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode DAG shortest-path distance; returns constraints + distance var.

    Each non-source distance equals the minimum over incoming edges, encoded
    as a disjunction of per-predecessor equalities guarded by dominance over
    every alternative predecessor. Vertices without predecessors are pinned
    to a sentinel larger than any real path weight.
    """
    max_weight = max((w for _u, _v, w in weighted_edges), default=1)
    sentinel = num_vertices * max_weight + 1

    predecessors: list[list[tuple[int, int]]] = [[] for _ in range(num_vertices)]
    for u, v, w in weighted_edges:
        predecessors[v].append((u, w))

    dist = [Int(f"dist_{i}") for i in range(num_vertices)]
    constraints: list[ConstraintExpr] = [dist[source] == 0]

    for x in range(num_vertices):
        if x == source:
            continue
        if not predecessors[x]:
            constraints.append(dist[x] == sentinel)
            continue
        alternatives: list[Any] = []
        for p, w in predecessors[x]:
            dominance = And(
                *[dist[x] <= IntVal(q_weight) + dist[q] for q, q_weight in predecessors[x]]
            )
            alternatives.append(And(dist[x] == dist[p] + IntVal(w), dominance))
        constraints.append(Or(*alternatives))

    return constraints, dist[target]


def greedy_topological_encoding(
    num_vertices: int,
    edges: Sequence[tuple[int, int]],
    target_vertex: int,
) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Encode the lexicographically-smallest topological order position.

    Ordering variables ``ord_t`` (vertex removed at round ``t``) and position
    variables ``pos_v`` are linked bidirectionally, constrained topologically,
    and forced greedy-minimal: whenever a smaller-labelled vertex was ready at
    round ``t``, the chosen vertex must precede it.
    """
    predecessors: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in edges:
        predecessors[v].append(u)

    order = [Int(f"ord_{t}") for t in range(num_vertices)]
    position = [Int(f"pos_{v}") for v in range(num_vertices)]

    constraints: list[ConstraintExpr] = [Distinct(*order)]
    for t in range(num_vertices):
        constraints.append(And(order[t] >= 0, order[t] < num_vertices))
        constraints.append(And(position[t] >= 0, position[t] < num_vertices))
    for t in range(num_vertices):
        for v in range(num_vertices):
            constraints.append(Implies(order[t] == v, position[v] == t))
    for u, v in edges:
        constraints.append(position[u] < position[v])
    for t in range(num_vertices):
        for w in range(num_vertices):
            ready_before = (
                BoolVal(True)
                if not predecessors[w]
                else And(*[position[p] < t for p in predecessors[w]])
            )
            constraints.append(Implies(And(position[w] > t, ready_before), order[t] < w))

    return constraints, position[target_vertex]


def rebuild_constraints(metadata: dict[str, Any]) -> tuple[list[ConstraintExpr], IntNumRef]:
    """Rebuild the Z3 encoding stored in a problem's metadata (used by ``verify``)."""
    variant = metadata["variant"]
    n = int(metadata["num_vertices"])
    if variant == GraphVariant.DAG_REACHABILITY.value:
        adjacency = [[int(x) for x in row] for row in metadata["adjacency"]]
        return reachability_encoding(n, adjacency, int(metadata["source"]))
    if variant == GraphVariant.DAG_SHORTEST_PATH.value:
        edges = [
            (int(u), int(v), int(w))
            for u, v, w in (tuple(item) for item in metadata["weighted_edges"])
        ]
        return shortest_path_encoding(n, edges, int(metadata["source"]), int(metadata["target"]))
    if variant == GraphVariant.DAG_TOPOLOGICAL_POSITION.value:
        plain_edges = [(int(u), int(v)) for u, v in (tuple(item) for item in metadata["edges"])]
        return greedy_topological_encoding(n, plain_edges, int(metadata["target_vertex"]))
    raise ValueError(f"unknown graphs variant {variant!r}")


class _Instance(NamedTuple):
    """Internal fully-specified instance awaiting verification and assembly."""

    variant: GraphVariant
    expected_answer: int
    answer_var: IntNumRef
    constraints: list[ConstraintExpr]
    title: str
    statement: str
    input_payload: dict[str, Any]
    extra_metadata: dict[str, Any]
    canonical_key: str


_REACHABILITY_STATEMENT = textwrap.dedent(
    """\
    You are given a directed acyclic graph with {n} vertices labelled 0 to {n_minus_1},
    described by adjacency lists. Starting from the source vertex s = {source}, a
    vertex is reachable when some directed path leads to it; the source itself is
    always reachable.

    Print how many vertices are reachable from s. The exact count is unique and
    its uniqueness has been formally proven for this instance with the Z3 SMT
    solver.
    """
)

_SHORTEST_PATH_STATEMENT = textwrap.dedent(
    """\
    You are given a directed acyclic graph with {n} vertices labelled 0 to
    {n_minus_1}. Every edge [u, v, w] goes from a lower to a higher label and has
    integer weight 1 <= w <= {max_w}; edges are listed in ascending (u, v) order.

    Print the minimum possible total weight of a path from source s = {source} to
    target t = {target}. The target is guaranteed reachable, the optimum is
    unique, and both facts have been formally proven for this instance with the
    Z3 SMT solver.
    """
)

_TOPOLOGICAL_STATEMENT = textwrap.dedent(
    """\
    You are given a directed acyclic graph with {n} vertices labelled 0 to
    {n_minus_1} and edge list [u, v].

    Run Kahn's algorithm with lexicographic tie-breaking: repeatedly remove the
    smallest-labelled vertex whose remaining in-degree is zero, appending it to
    the removal order (rounds are numbered from 0). Print the round at which the
    designated vertex {target} is removed. The resulting removal order is unique;
    existence and uniqueness of the answer have been formally proven with the
    Z3 SMT solver.
    """
)

_REACHABILITY_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    n = data["num_vertices"]
    adjacency = data["adjacency"]
    source = data["source"]

    seen = [0] * n
    seen[source] = 1
    stack = [source]
    while stack:
        vertex = stack.pop()
        for nxt in adjacency[vertex]:
            if not seen[nxt]:
                seen[nxt] = 1
                stack.append(nxt)
    total = 0
    for flag in seen:
        if flag:
            total += 1
    print(total)
    """
)

_SHORTEST_PATH_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    n = data["num_vertices"]
    edges = data["edges"]
    source = data["source"]
    target = data["target"]

    infinity = float("inf")
    dist = [infinity] * n
    dist[source] = 0
    for u, v, w in edges:
        if dist[u] != infinity and dist[u] + w < dist[v]:
            dist[v] = dist[u] + w
    print(dist[target])
    """
)

_TOPOLOGICAL_REFERENCE = textwrap.dedent(
    """\
    import json
    import sys

    data = json.load(sys.stdin)
    n = data["num_vertices"]
    edges = data["edges"]
    target_vertex = data["target_vertex"]

    successors = [[] for _ in range(n)]
    predecessors = [[] for _ in range(n)]
    for u, v in edges:
        successors[u].append(v)
        predecessors[v].append(u)

    indegree = [len(preds) for preds in predecessors]
    order = []
    ready = [vertex for vertex in range(n) if indegree[vertex] < 1]
    while ready:
        ready.sort()
        current = ready.pop(0)
        order.append(current)
        if current == target_vertex:
            break
        for nxt in successors[current]:
            indegree[nxt] -= 1
            if indegree[nxt] < 1:
                ready.append(nxt)

    print(order.index(target_vertex))
    """
)


@register
class GraphInvariantsGenerator(BaseGenerator):
    """Generate DAG invariant problems whose answers are proven unique by Z3."""

    domain: ClassVar[str] = "graphs"
    name: ClassVar[str] = "graph_invariants"

    TIER_VERTEX_COUNTS: ClassVar[dict[DifficultyLevel, tuple[int, int]]] = {
        DifficultyLevel.EASY: (3, 4),
        DifficultyLevel.MEDIUM: (4, 7),
        DifficultyLevel.HARD: (6, 8),
        DifficultyLevel.EXTREME: (7, 8),
    }

    TIER_EDGE_DENSITY: ClassVar[dict[DifficultyLevel, float]] = {
        DifficultyLevel.EASY: 0.22,
        DifficultyLevel.MEDIUM: 0.35,
        DifficultyLevel.HARD: 0.45,
        DifficultyLevel.EXTREME: 0.55,
    }

    def __init__(
        self,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        max_value: int = 9,
        difficulty: str | DifficultyLevel = DifficultyLevel.MEDIUM,
        variants: Sequence[str | GraphVariant] | None = None,
        verifier: Z3Verifier | None = None,
        timeout_ms: int = Z3Verifier.DEFAULT_TIMEOUT_MS,
    ) -> None:
        self.difficulty = DifficultyLevel.from_value(difficulty)
        tier_min, tier_max = self.TIER_VERTEX_COUNTS[self.difficulty]
        min_length = tier_min if min_length is None else min_length
        max_length = tier_max if max_length is None else max_length
        if min_length < 3:
            raise ValueError(f"min_length (vertex count) must be >= 3, got {min_length}")
        if max_length < min_length:
            raise ValueError(f"max_length ({max_length}) must be >= min_length ({min_length})")
        if max_length > 8:
            raise ValueError(f"max_length (vertex count) must be <= 8, got {max_length}")
        if not 2 <= max_value <= 30:
            raise ValueError(
                f"max_value (edge weight bound) must be within [2, 30], got {max_value}"
            )
        self.min_vertices = min_length
        self.max_vertices = max_length
        self.max_weight = max_value
        self.edge_density = self.TIER_EDGE_DENSITY[self.difficulty]
        if variants is None:
            self.variants: tuple[GraphVariant, ...] = tuple(GraphVariant)
        else:
            try:
                self.variants = tuple(GraphVariant(variant) for variant in variants)
            except ValueError as error:
                raise ValueError(f"unknown graphs variant: {error}") from None
        if not self.variants:
            raise ValueError("at least one variant must be enabled")
        self.verifier = verifier if verifier is not None else Z3Verifier(timeout_ms=timeout_ms)

    def generate(self, seed: int) -> VerifiedProblem:
        """Generate one verified problem; see :meth:`BaseGenerator.generate`."""
        rng = random.Random(seed)
        variant = self.variants[rng.randrange(len(self.variants))]

        builder = {
            GraphVariant.DAG_REACHABILITY: self._build_reachability_instance,
            GraphVariant.DAG_SHORTEST_PATH: self._build_shortest_path_instance,
            GraphVariant.DAG_TOPOLOGICAL_POSITION: self._build_topological_instance,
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

    def _sample_dag(self, rng: random.Random) -> tuple[int, list[tuple[int, int, int]]]:
        """Sample a random DAG with edges strictly increasing in vertex label.

        Every vertex except 0 receives at least one incoming edge, so only the
        chosen source can be rootless.
        """
        n = rng.randint(self.min_vertices, self.max_vertices)
        for _attempt in range(_MAX_CONSTRUCTION_ATTEMPTS):
            edges: list[tuple[int, int, int]] = []
            has_incoming = {0}
            for u in range(n - 1):
                for v in range(u + 1, n):
                    if rng.random() < self.edge_density:
                        edges.append((u, v, rng.randint(1, self.max_weight)))
                        has_incoming.add(v)
            missing = [v for v in range(1, n) if v not in has_incoming]
            for v in missing:
                u = rng.randrange(v)
                edges.append((u, v, rng.randint(1, self.max_weight)))
            if len(edges) >= n - 1:
                edges.sort()
                return n, edges
        raise GenerationError("could not sample a suitable DAG")

    def _build_reachability_instance(self, rng: random.Random) -> _Instance:
        n, weighted_edges = self._sample_dag(rng)
        adjacency: list[list[int]] = [[] for _ in range(n)]
        for u, v, _w in weighted_edges:
            adjacency[u].append(v)
        source = 0
        oracle = len(reachable_set(n, adjacency, source))
        constraints, answer_var = reachability_encoding(n, adjacency, source)

        canonical = f"{adjacency}|src={source}"
        return _Instance(
            variant=GraphVariant.DAG_REACHABILITY,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=f"DAG Reachability Count (n={n})",
            statement=_REACHABILITY_STATEMENT.format(n=n, n_minus_1=n - 1, source=source),
            input_payload={"num_vertices": n, "adjacency": adjacency, "source": source},
            extra_metadata={
                "variant": GraphVariant.DAG_REACHABILITY.value,
                "num_vertices": n,
                "adjacency": adjacency,
                "source": source,
            },
            canonical_key=canonical,
        )

    def _build_shortest_path_instance(self, rng: random.Random) -> _Instance:
        for _attempt in range(_MAX_CONSTRUCTION_ATTEMPTS):
            n, weighted_edges = self._sample_dag(rng)
            source, target = 0, n - 1
            oracle = shortest_distance(n, weighted_edges, source, target)
            if oracle is not None:
                break
        else:
            raise GenerationError("could not construct a connected shortest-path instance")

        plain_edges = [(u, v) for u, v, _w in weighted_edges]
        constraints, answer_var = shortest_path_encoding(n, weighted_edges, source, target)

        canonical = f"{weighted_edges}|s={source}|t={target}"
        return _Instance(
            variant=GraphVariant.DAG_SHORTEST_PATH,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=f"DAG Shortest Path (n={n}, weight {oracle})",
            statement=_SHORTEST_PATH_STATEMENT.format(
                n=n, n_minus_1=n - 1, max_w=self.max_weight, source=source, target=target
            ),
            input_payload={
                "num_vertices": n,
                "edges": [[u, v, w] for u, v, w in weighted_edges],
                "source": source,
                "target": target,
            },
            extra_metadata={
                "variant": GraphVariant.DAG_SHORTEST_PATH.value,
                "num_vertices": n,
                "weighted_edges": [[u, v, w] for u, v, w in weighted_edges],
                "edges": [[u, v] for u, v in plain_edges],
                "source": source,
                "target": target,
            },
            canonical_key=canonical,
        )

    def _build_topological_instance(self, rng: random.Random) -> _Instance:
        n, weighted_edges = self._sample_dag(rng)
        edges = [(u, v) for u, v, _w in weighted_edges]
        candidates = [v for v in range(1, n)]
        target_vertex = rng.choice(candidates)
        order = greedy_topological_order(n, edges)
        if target_vertex not in order:
            raise GenerationError("greedy order does not cover the target vertex")
        oracle = order.index(target_vertex)

        constraints, answer_var = greedy_topological_encoding(n, edges, target_vertex)

        canonical = f"{edges}|target={target_vertex}"
        return _Instance(
            variant=GraphVariant.DAG_TOPOLOGICAL_POSITION,
            expected_answer=oracle,
            answer_var=answer_var,
            constraints=constraints,
            title=f"DAG Topological Position (n={n}, vertex {target_vertex})",
            statement=_TOPOLOGICAL_STATEMENT.format(n=n, n_minus_1=n - 1, target=target_vertex),
            input_payload={
                "num_vertices": n,
                "edges": [[u, v] for u, v in edges],
                "target_vertex": target_vertex,
            },
            extra_metadata={
                "variant": GraphVariant.DAG_TOPOLOGICAL_POSITION.value,
                "num_vertices": n,
                "edges": [[u, v] for u, v in edges],
                "target_vertex": target_vertex,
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
            GraphVariant.DAG_REACHABILITY: _REACHABILITY_REFERENCE,
            GraphVariant.DAG_SHORTEST_PATH: _SHORTEST_PATH_REFERENCE,
            GraphVariant.DAG_TOPOLOGICAL_POSITION: _TOPOLOGICAL_REFERENCE,
        }[instance.variant]

        constraints = [
            Constraint(
                name="graph_shape",
                expression=(
                    "the input is a DAG: every edge (u, v) satisfies u < v, "
                    f"weights lie in [1, {self.max_weight}]"
                ),
                description="Label-increasing edges guarantee acyclicity by construction.",
            ),
            Constraint(
                name="solution_existence",
                expression=_sexpr(And(*instance.constraints)),
                description=(
                    "The declarative semantics of the task over the concrete graph; "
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
            "required": ["num_vertices"],
            "properties": {"num_vertices": {"type": "integer", "minimum": 3, "maximum": 8}},
            "additionalProperties": True,
        }
        del instance
        return schema


def _sexpr(expr: Any, limit: int = _SEXPR_LIMIT) -> str:
    text = expr.sexpr()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


__all__ = [
    "GraphInvariantsGenerator",
    "GraphVariant",
    "greedy_topological_encoding",
    "greedy_topological_order",
    "reachability_encoding",
    "reachable_set",
    "rebuild_constraints",
    "shortest_distance",
    "shortest_path_encoding",
]
