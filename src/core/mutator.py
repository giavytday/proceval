"""AST-based mutation testing engine for reference solutions.

Generates single-site mutants of Python source by flipping:

* comparison operators ``>`` <-> ``>=`` and ``==`` <-> ``!=``
* boundary arithmetic ``+ 1`` <-> ``- 1`` (right-hand literal one only)
* boolean literals ``True`` <-> ``False``

Each mutant is executed against the problem's test cases inside the sandbox.
A mutant is *killed* when any test case produces different output, a nonzero
exit code, or a timeout. The Mutation Kill Score is ``killed / total``;
generated benchmark problems must reach a score of exactly ``1.0``.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from src.core.sandbox import SandboxLimits, SandboxResult, run_python
from src.core.schema import TestCase, VerifiedProblem


class MutationKind(StrEnum):
    """Categories of supported single-site mutations."""

    COMPARISON_FLIP = "comparison_flip"
    BOUNDARY_ARITHMETIC = "boundary_arithmetic"
    BOOLEAN_FLAG = "boolean_flag"


class MutantStatus(StrEnum):
    """Outcome status for an executed mutant."""

    KILLED = "killed"
    SURVIVED = "survived"


_COMPARISON_FLIPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}


@dataclass(frozen=True, slots=True)
class Mutant:
    """A single mutated program derived from a reference solution."""

    mutant_id: str
    kind: MutationKind
    description: str
    line: int
    source: str


@dataclass(frozen=True, slots=True)
class MutantOutcome:
    """Execution result for one mutant against all test cases."""

    mutant_id: str
    kind: MutationKind
    description: str
    line: int
    status: MutantStatus
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class MutationReport:
    """Aggregate mutation-audit result for one problem."""

    problem_id: str
    domain: str
    variant: str
    total_mutants: int
    killed: int
    survived: int
    kill_score: float
    survivors: tuple[MutantOutcome, ...] = field(default_factory=tuple)
    outcomes: tuple[MutantOutcome, ...] = field(default_factory=tuple)
    duration_ms: float = 0.0

    @property
    def fully_killed(self) -> bool:
        return self.survived == 0


def _describe_comparison(old: str, new: str) -> str:
    return f"flipped comparison operator {old!r} -> {new!r}"


def _candidate_nodes(tree: ast.AST) -> Iterator[tuple[MutationKind, str, ast.AST]]:
    """Yield ``(kind, human_description, node)`` for every mutable site."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op in node.ops:
                flip = _COMPARISON_FLIPS.get(type(op))
                if flip is not None:
                    yield (
                        MutationKind.COMPARISON_FLIP,
                        _describe_comparison(type(op).__name__, flip.__name__),
                        node,
                    )
                    break
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
            getattr(node, "op", None), (ast.Add, ast.Sub)
        ):
            operand = node.right if isinstance(node, ast.BinOp) else node.value
            if (
                isinstance(operand, ast.Constant)
                and type(operand.value) is int
                and operand.value == 1
            ):
                old_name = type(node.op).__name__
                new_name = "Sub" if isinstance(node.op, ast.Add) else "Add"
                yield (
                    MutationKind.BOUNDARY_ARITHMETIC,
                    f"flipped boundary arithmetic {old_name} 1 -> {new_name} 1",
                    node,
                )
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            yield (
                MutationKind.BOOLEAN_FLAG,
                f"flipped boolean flag {node.value!r} -> {not node.value!r}",
                node,
            )


def _apply_mutation(tree: ast.AST, target_index: int) -> None:
    """Mutate the ``target_index``-th candidate site of ``tree`` in place."""
    nodes = [node for _kind, _description, node in _candidate_nodes(tree)]
    node = nodes[target_index]

    if isinstance(node, ast.Compare):
        for position, op in enumerate(node.ops):
            flip_type = _COMPARISON_FLIPS.get(type(op))
            if flip_type is not None:
                node.ops[position] = flip_type()
                return
        raise ValueError("comparison site vanished during mutation")
    if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, (ast.Add, ast.Sub)):
        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
        return
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        node.value = not node.value
        return
    raise ValueError(f"unsupported mutation target: {node!r}")


class AstMutator:
    """Generate and execute mutants of reference solutions inside the sandbox."""

    def __init__(
        self,
        *,
        limits: SandboxLimits | None = None,
        executable: str = sys.executable,
        max_workers: int = 4,
    ) -> None:
        self.limits = limits or SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25)
        self.executable = executable
        self.max_workers = max(1, max_workers)

    def generate_mutants(self, source: str) -> list[Mutant]:
        """Produce every single-site mutant for ``source``.

        Raises:
            SyntaxError: If ``source`` is not valid Python.
        """
        tree = ast.parse(source)
        sites = list(_candidate_nodes(tree))
        mutants: list[Mutant] = []
        for index, (kind, description, node) in enumerate(sites):
            fresh_tree = ast.parse(source)
            _apply_mutation(fresh_tree, index)
            mutants.append(
                Mutant(
                    mutant_id=f"m{index:03d}",
                    kind=kind,
                    description=description,
                    line=int(getattr(node, "lineno", 0)),
                    source=ast.unparse(fresh_tree),
                )
            )
        return mutants

    async def audit_problem(
        self,
        problem: VerifiedProblem,
        *,
        semaphore: asyncio.Semaphore | None = None,
    ) -> MutationReport:
        """Run all mutants of ``problem``'s reference solution and score them."""
        started = time.perf_counter()
        mutants = self.generate_mutants(problem.spec.reference_solution)
        gate = semaphore or asyncio.Semaphore(self.max_workers)

        async def run_one(mutant: Mutant) -> MutantOutcome:
            async with gate:
                return await self._execute_mutant(mutant, problem.test_cases)

        outcomes = await asyncio.gather(*(run_one(mutant) for mutant in mutants))
        duration_ms = (time.perf_counter() - started) * 1000.0
        return self._build_report(problem, list(outcomes), duration_ms)

    async def audit_problem_stepwise(
        self,
        problem: VerifiedProblem,
        *,
        on_outcome: Callable[[MutantOutcome], None] | None = None,
    ) -> MutationReport:
        """Run mutants sequentially, invoking ``on_outcome`` after each.

        Sequential execution suits live demos and progress UIs where each
        result should appear as soon as it is known.
        """
        started = time.perf_counter()
        mutants = self.generate_mutants(problem.spec.reference_solution)
        outcomes: list[MutantOutcome] = []
        for mutant in mutants:
            outcome = await self._execute_mutant(mutant, problem.test_cases)
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
        duration_ms = (time.perf_counter() - started) * 1000.0
        return self._build_report(problem, outcomes, duration_ms)

    def _build_report(
        self,
        problem: VerifiedProblem,
        outcomes: list[MutantOutcome],
        duration_ms: float,
    ) -> MutationReport:
        killed = sum(1 for outcome in outcomes if outcome.status is MutantStatus.KILLED)
        survivors = tuple(o for o in outcomes if o.status is MutantStatus.SURVIVED)
        total = len(outcomes)
        score = (killed / total) if total else 1.0
        return MutationReport(
            problem_id=problem.spec.id,
            domain=problem.spec.domain,
            variant=problem.spec.variant,
            total_mutants=total,
            killed=killed,
            survived=len(survivors),
            kill_score=score,
            survivors=survivors,
            outcomes=tuple(outcomes),
            duration_ms=duration_ms,
        )

    async def audit_many(
        self,
        problems: Sequence[VerifiedProblem],
        *,
        progress_callback: Callable[[int], None] | None = None,
    ) -> list[MutationReport]:
        """Audit several problems sequentially, reporting progress after each."""
        reports: list[MutationReport] = []
        semaphore = asyncio.Semaphore(self.max_workers)
        for offset, problem in enumerate(problems):
            reports.append(await self.audit_problem(problem, semaphore=semaphore))
            if progress_callback is not None:
                progress_callback(offset + 1)
        return reports

    def audit_many_sync(
        self,
        problems: Sequence[VerifiedProblem],
        *,
        progress_callback: Callable[[int], None] | None = None,
    ) -> list[MutationReport]:
        """Blocking wrapper around :meth:`audit_many`."""
        return asyncio.run(self.audit_many(problems, progress_callback=progress_callback))

    async def _execute_mutant(
        self,
        mutant: Mutant,
        test_cases: Sequence[TestCase],
    ) -> MutantOutcome:
        """Execute one mutant; it survives only if every test case still passes."""
        for test_case in test_cases:
            result = await run_python(
                mutant.source,
                stdin_data=json.dumps(test_case.input),
                limits=self.limits,
                executable=self.executable,
            )
            verdict = _classify_execution(result, test_case.expected_output)
            if verdict is not None:
                return MutantOutcome(
                    mutant_id=mutant.mutant_id,
                    kind=mutant.kind,
                    description=mutant.description,
                    line=mutant.line,
                    status=MutantStatus.KILLED,
                    detail=f"{test_case.id}: {verdict}",
                )
        return MutantOutcome(
            mutant_id=mutant.mutant_id,
            kind=mutant.kind,
            description=mutant.description,
            line=mutant.line,
            status=MutantStatus.SURVIVED,
            detail="output identical on all test cases",
        )


def _classify_execution(result: SandboxResult, expected_output: Any) -> str | None:
    """Return a kill reason for ``result``, or ``None`` if output matches."""
    if result.timed_out:
        return "execution timed out"
    if result.returncode != 0:
        tail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
        return f"nonzero exit {result.returncode}: {tail}"
    produced_lines = result.stdout.strip().splitlines()
    produced = produced_lines[-1].strip() if produced_lines else ""
    if produced != str(expected_output):
        return f"expected {str(expected_output)!r}, got {produced!r}"
    return None


__all__ = [
    "AstMutator",
    "Mutant",
    "MutantOutcome",
    "MutationKind",
    "MutationReport",
    "MutantStatus",
]
