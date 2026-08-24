"""Unit tests for the AST mutation engine."""

from __future__ import annotations

import asyncio

import pytest

from src.core.mutator import AstMutator, MutantStatus, MutationKind
from src.core.schema import (
    ProblemSpec,
    VerificationResult,
    VerifiedProblem,
)
from src.core.schema import (
    TestCase as SchemaTestCase,
)


def make_problem(source: str, payload: dict, expected: int) -> VerifiedProblem:
    spec = ProblemSpec(
        id="mutant-target",
        domain="arrays",
        variant="test_variant",
        title="Mutation target",
        statement="irrelevant",
        difficulty="easy",
        constraints=[],
        input_schema={},
        output_schema={},
        reference_solution=source,
        metadata={},
    )
    test_case = SchemaTestCase(
        id="mutant-target-t0", problem_id="mutant-target", input=payload, expected_output=expected
    )
    return VerifiedProblem(
        spec=spec,
        test_cases=[test_case],
        verification=VerificationResult(status="sat", unique=True),
    )


@pytest.fixture
def mutator() -> AstMutator:
    return AstMutator()


class TestMutantGeneration:
    def test_comparison_flips_gt_and_eq(self, mutator: AstMutator) -> None:
        source = "value = 1 if 2 > 1 else 0\nother = value == 1\n"
        mutants = mutator.generate_mutants(source)
        kinds = {mutant.kind for mutant in mutants}
        assert kinds == {MutationKind.COMPARISON_FLIP}
        assert len(mutants) == 2
        joined = "\n".join(mutant.source for mutant in mutants)
        assert ">=" in joined
        assert "!=" in joined
        assert all(mutant.line >= 1 for mutant in mutants)

    def test_boundary_arithmetic_only_for_literal_one(self, mutator: AstMutator) -> None:
        source = "a = x + 1\nb = x - 1\nc = x + 2\nd += 1\n"
        mutants = mutator.generate_mutants(source)
        boundary = [m for m in mutants if m.kind is MutationKind.BOUNDARY_ARITHMETIC]
        assert len(boundary) == 3
        joined = "\n".join(mutant.source for mutant in boundary)
        assert "d -= 1" in joined
        for mutant in mutants:
            assert "+ 2" in mutant.source or "- 2" in mutant.source

    def test_boolean_flag_flip_ignores_integers(self, mutator: AstMutator) -> None:
        source = "flag = True\noff = False\nzero = 0\none = 1\n"
        mutants = mutator.generate_mutants(source)
        bool_mutants = [m for m in mutants if m.kind is MutationKind.BOOLEAN_FLAG]
        assert len(bool_mutants) == 2
        joined = "\n".join(mutant.source for mutant in bool_mutants)
        assert "flag = False" in joined
        assert "off = True" in joined
        assert all("zero = 0" in mutant.source and "one = 1" in mutant.source for mutant in mutants)

    def test_plain_integers_are_not_treated_as_flags(self, mutator: AstMutator) -> None:
        assert mutator.generate_mutants("x = 1\ny = 0\n") == []

    def test_syntax_errors_propagate(self, mutator: AstMutator) -> None:
        with pytest.raises(SyntaxError):
            mutator.generate_mutants("def broken(:\n")


class TestMutantExecution:
    def test_boundary_mutant_is_killed(self, mutator: AstMutator) -> None:
        problem = make_problem(
            'import json\nimport sys\ndata = json.load(sys.stdin)\nprint(data["x"] + 1)\n',
            {"x": 5},
            6,
        )
        report = asyncio.run(mutator.audit_problem(problem))
        assert report.total_mutants == 1
        assert report.survived == 0
        assert report.kill_score == 1.0
        assert report.fully_killed

    def test_surviving_mutant_is_detected(self, mutator: AstMutator) -> None:
        redundant = "flag = True\nif flag:\n    print(7)\nelse:\n    print(7)\n"
        problem = make_problem(redundant, {}, 7)
        report = asyncio.run(mutator.audit_problem(problem))
        assert report.total_mutants >= 1
        assert report.survived == report.total_mutants
        assert report.kill_score == 0.0
        assert not report.fully_killed
        assert {survivor.status for survivor in report.survivors} == {MutantStatus.SURVIVED}

    def test_timeout_counts_as_kill(self, mutator: AstMutator) -> None:
        infinite = (
            "import json\nimport sys\ndata = json.load(sys.stdin)\n"
            "steps = 0\nwhile steps < data['n']:\n    steps += 1\nprint(steps)\n"
        )
        problem = make_problem(infinite, {"n": 3}, 3)
        report = asyncio.run(mutator.audit_problem(problem))
        assert report.total_mutants == 1
        assert report.killed == 1
        assert report.survivors == ()

    def test_crashing_mutant_counts_as_kill(self, mutator: AstMutator) -> None:
        crashing_guard = (
            "import json\nimport sys\ndata = json.load(sys.stdin)\n"
            "if data['n'] >= 1:\n    print(7)\nelse:\n    print(10 // 0)\n"
        )
        problem = make_problem(crashing_guard, {"n": 1}, 7)
        report = asyncio.run(mutator.audit_problem(problem))
        assert report.total_mutants == 1
        assert report.killed == 1
        assert "exit" in (report.survivors[0].detail if report.survivors else "exit") or (
            report.killed == 1
        )

    def test_audit_many_reports_each_problem(self, mutator: AstMutator) -> None:
        killer = make_problem(
            "import json\nimport sys\ndata = json.load(sys.stdin)\nprint(data['x'] * 2)\n",
            {"x": 4},
            8,
        )
        reports = asyncio.run(
            mutator.audit_many([killer, killer], progress_callback=lambda _n: None)
        )
        assert len(reports) == 2
        assert all(report.fully_killed for report in reports)

    def test_generated_array_problems_fully_killed(self) -> None:
        from src.generators.array_invariants import ArrayInvariantsGenerator

        gen = ArrayInvariantsGenerator()
        mutator = AstMutator()
        for seed in range(3):
            problem = gen.generate(seed)
            report = asyncio.run(mutator.audit_problem(problem))
            assert report.total_mutants >= 1, f"no mutants generated for seed {seed}"
            assert report.fully_killed, f"survivors on seed {seed}: {report.survivors}"


class TestFullPipelineKillScore:
    def test_all_domains_reach_perfect_kill_score(self) -> None:
        from src.generators.array_invariants import ArrayInvariantsGenerator
        from src.generators.graph_invariants import GraphInvariantsGenerator
        from src.generators.state_machine import StateMachineGenerator

        generators = [
            ("arrays", ArrayInvariantsGenerator()),
            ("graphs", GraphInvariantsGenerator(min_length=3, max_length=5)),
            ("automata", StateMachineGenerator(min_length=2, max_length=4)),
        ]
        mutator = AstMutator(limits=AstMutator().limits)
        for domain, generator in generators:
            for seed in range(4):
                problem = generator.generate(seed)
                report = asyncio.run(mutator.audit_problem(problem))
                assert report.total_mutants >= 1, f"{domain} seed {seed}: no mutants"
                assert report.fully_killed, (
                    f"{domain} seed {seed}: surviving mutants "
                    f"{[(s.mutant_id, s.description) for s in report.survivors]}"
                )
                assert problem.test_cases[0].expected_output is not None
