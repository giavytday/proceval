"""Interactive Streamlit dashboards for proceval artifacts.

Module-level helpers (:func:`constraint_rows`, :func:`mutant_diffs`,
:func:`leaderboard_rows`, :func:`error_matrix`, :func:`passk_rows`) are pure
and unit-testable without Streamlit installed; :func:`render` performs the
Streamlit UI composition and is only invoked by ``streamlit run`` (or the
``proceval ui`` CLI command).
"""

from __future__ import annotations

import difflib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.core.mutator import AstMutator
from src.core.schema import VerifiedProblem
from src.eval.metrics import EvaluationReport

_ERROR_CATEGORY_ORDER: tuple[str, ...] = (
    "SyntaxError",
    "Timeout",
    "AssertionFail",
    "OOM",
    "RuntimeError",
)


def load_problems(path: str | Path) -> list[VerifiedProblem]:
    """Load a JSONL dataset (thin wrapper kept for UI/test symmetry)."""
    from src.exporters.jsonl import load_dataset

    return load_dataset(path)


def load_report(path: str | Path) -> EvaluationReport:
    """Load an evaluation report JSON."""
    return EvaluationReport.model_validate_json(Path(path).read_text(encoding="utf-8"))


def problem_options(problems: Sequence[VerifiedProblem]) -> list[str]:
    """Display labels for selectboxes, preserving dataset order."""
    return [f"{p.spec.id}  [{p.spec.difficulty.value}]" for p in problems]


def constraint_rows(problem: VerifiedProblem) -> list[dict[str, str]]:
    """Flatten the Z3 constraint block for tabular rendering."""
    return [
        {
            "name": constraint.name,
            "expression": constraint.expression,
            "description": constraint.description or "",
        }
        for constraint in problem.spec.constraints
    ]


def mutant_diffs(
    problem: VerifiedProblem,
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Generate mutants and their unified diffs against the reference solution."""
    mutator = AstMutator()
    reference = problem.spec.reference_solution
    reference_lines = reference.splitlines(keepends=True)
    diffs: list[dict[str, Any]] = []
    for mutant in mutator.generate_mutants(reference)[:limit]:
        diff = difflib.unified_diff(
            reference_lines,
            mutant.source.splitlines(keepends=True),
            fromfile=f"{problem.spec.id} (reference)",
            tofile=f"{mutant.mutant_id} [{mutant.kind.value}] line {mutant.line}",
        )
        diffs.append(
            {
                "mutant_id": mutant.mutant_id,
                "kind": mutant.kind.value,
                "description": mutant.description,
                "line": mutant.line,
                "diff": "".join(diff),
            }
        )
    return diffs


def run_kill_log(problem: VerifiedProblem) -> list[dict[str, Any]]:
    """Execute all mutants of a problem and return per-mutant outcomes."""
    import asyncio

    from src.core.mutator import AstMutator
    from src.core.sandbox import SandboxLimits

    mutator = AstMutator(limits=SandboxLimits(cpu_seconds=1.0, grace_seconds=0.25))
    report = asyncio.run(mutator.audit_problem(problem))
    return [
        {
            "mutant_id": outcome.mutant_id,
            "kind": outcome.kind.value,
            "line": outcome.line,
            "status": outcome.status.value,
            "detail": outcome.detail or "",
        }
        for outcome in report.outcomes
    ]


def leaderboard_rows(report: EvaluationReport) -> list[dict[str, Any]]:
    """One row per problem for the evaluation leaderboard."""
    return [
        {
            "problem_id": summary.problem_id,
            "domain": summary.domain,
            "variant": summary.variant,
            "difficulty": summary.difficulty,
            "passed": summary.passed_count,
            "samples": summary.samples_total,
            "accuracy": round(summary.accuracy, 4),
            "solved": summary.solved,
            "tokens": summary.total_tokens,
        }
        for summary in report.problems
    ]


def error_matrix(report: EvaluationReport) -> dict[str, dict[str, int]]:
    """Domain x error-category counts derived from sample outcomes."""
    domains = sorted({summary.domain for summary in report.problems})
    matrix = {domain: {category: 0 for category in _ERROR_CATEGORY_ORDER} for domain in domains}
    for summary in report.problems:
        for outcome in summary.outcomes:
            if not outcome.passed and outcome.status in matrix.get(summary.domain, {}):
                matrix[summary.domain][outcome.status] += 1
    return matrix


def passk_rows(report: EvaluationReport) -> list[dict[str, Any]]:
    """Aggregate Pass@k values as chart-ready rows."""
    return [
        {"k": int(k), "pass_at_k": value}
        for k, value in sorted(report.aggregate_pass_at_k.items(), key=lambda kv: int(kv[0]))
    ]


def test_case_preview(problem: VerifiedProblem) -> str:
    """Pretty-printed JSON of the canonical test case."""
    if not problem.test_cases:
        return "{}"
    return json.dumps(
        {
            "input": problem.test_cases[0].input,
            "expected_output": problem.test_cases[0].expected_output,
        },
        indent=2,
        sort_keys=True,
    )


def render() -> None:  # pragma: no cover - requires a Streamlit runtime
    """Compose the Streamlit dashboard."""
    import streamlit as st

    st.set_page_config(page_title="proceval", layout="wide")
    st.title("proceval — verified benchmark console")

    dataset_env = os.environ.get("PROCEVAL_UI_DATASET")
    results_env = os.environ.get("PROCEVAL_UI_RESULTS")

    explorer_tab, mutation_tab, leaderboard_tab = st.tabs(
        ["Problem Explorer", "Mutation Inspector", "Evaluation Leaderboard"]
    )

    problems: list[VerifiedProblem] = []
    with explorer_tab:
        dataset_path = st.text_input("Dataset (JSONL)", value=dataset_env or "")
        if dataset_path:
            try:
                problems = load_problems(dataset_path)
                st.success(f"Loaded {len(problems)} problems.")
            except (ValueError, FileNotFoundError) as exc:
                st.error(f"Failed to load dataset: {exc}")
        if problems:
            labels = problem_options(problems)
            choice = st.selectbox("Problem", labels)
            selected = problems[labels.index(choice)]
            st.subheader(selected.spec.title)
            st.caption(
                f"domain={selected.spec.domain} variant={selected.spec.variant} "
                f"difficulty={selected.spec.difficulty.value} "
                f"verification={selected.verification.status}/unique={selected.verification.unique}"
            )
            st.markdown(selected.spec.statement)
            st.dataframe(constraint_rows(selected), use_container_width=True, hide_index=True)
            st.code(selected.spec.reference_solution, language="python")
            st.json(json.loads(test_case_preview(selected)))

    with mutation_tab:
        if problems:
            labels = problem_options(problems)
            choice = st.selectbox("Problem", labels, key="mutation-problem")
            selected = problems[labels.index(choice)]
            left, right = st.columns(2)
            with left:
                st.markdown("**Reference solution**")
                st.code(selected.spec.reference_solution, language="python")
            with right:
                st.markdown("**AST mutants (unified diff)**")
                for entry in mutant_diffs(selected):
                    st.caption(
                        f"{entry['mutant_id']} · {entry['kind']} · line {entry['line']} — "
                        f"{entry['description']}"
                    )
                    st.code(entry["diff"] or "(no textual diff)", language="diff")
            if st.button("Run kill log for this problem"):
                st.dataframe(run_kill_log(selected), use_container_width=True, hide_index=True)
        else:
            st.info("Load a dataset in the Problem Explorer tab to inspect mutations.")

    with leaderboard_tab:
        results_path = st.text_input("Evaluation report (JSON)", value=results_env or "")
        if results_path:
            try:
                report = load_report(results_path)
            except (ValueError, FileNotFoundError) as exc:
                st.error(f"Failed to load report: {exc}")
                return
            st.caption(
                f"model={report.model_name} strategy={report.strategy} "
                f"problems={report.num_problems} tokens={report.total_tokens:,}"
            )
            st.dataframe(leaderboard_rows(report), use_container_width=True, hide_index=True)
            try:
                import plotly.express as px
                import plotly.graph_objects as go

                passk = passk_rows(report)
                if passk:
                    fig = px.bar(
                        passk,
                        x="k",
                        y="pass_at_k",
                        title="Unbiased Pass@k",
                        labels={"k": "k", "pass_at_k": "Pass@k"},
                    )
                    fig.update_yaxes(range=[0, 1])
                    st.plotly_chart(fig, use_container_width=True)

                matrix = error_matrix(report)
                if any(sum(row.values()) for row in matrix.values()):
                    heat = px.imshow(
                        [[row[c] for c in next(iter(matrix.values()))] for row in matrix.values()],
                        x=list(next(iter(matrix.values())).keys()),
                        y=list(matrix.keys()),
                        text_auto=True,
                        color_continuous_scale="Reds",
                        title="Failure modes by domain",
                    )
                    st.plotly_chart(heat, use_container_width=True)

                sampled = [p for p in report.problems if p.samples_total and p.total_tokens]
                if sampled:
                    pareto = go.Figure(
                        data=[
                            go.Scatter(
                                x=[max(p.total_tokens, 1) for p in sampled],
                                y=[p.accuracy for p in sampled],
                                mode="markers",
                                text=[p.problem_id for p in sampled],
                                marker={"color": [p.difficulty for p in sampled]},
                            )
                        ]
                    )
                    pareto.update_layout(
                        title="Compute vs accuracy",
                        xaxis_title="Tokens per problem (log)",
                        yaxis_title="Pass rate",
                        xaxis_type="log",
                    )
                    st.plotly_chart(pareto, use_container_width=True)
            except ImportError:
                st.warning('Install the ui extra for charts: pip install "proceval[ui]"')
        else:
            st.info("Provide an evaluation report path to render the leaderboard.")


if __name__ == "__main__":
    render()
