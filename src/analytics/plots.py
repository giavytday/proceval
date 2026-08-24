"""Publication-quality analytics figures for evaluation reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # noqa: E402 -- headless-safe backend; precedes pyplot import
import matplotlib.pyplot as plt  # noqa: E402

from src.eval.metrics import ErrorCategory, EvaluationReport, ProblemSummary  # noqa: E402

FigureDestination = str | Path

TIER_ORDER: tuple[str, ...] = ("easy", "medium", "hard", "extreme")
_CATEGORY_ORDER: tuple[str, ...] = (
    ErrorCategory.SYNTAX_ERROR.value,
    ErrorCategory.TIMEOUT.value,
    ErrorCategory.ASSERTION_FAIL.value,
    ErrorCategory.OOM.value,
    ErrorCategory.RUNTIME_ERROR.value,
)
_DOMAIN_COLORS = {"arrays": "#4C72B0", "graphs": "#DD8452", "automata": "#55A868"}


@dataclass(frozen=True, slots=True)
class MutationAccuracyPoint:
    """One (mutation kill score, task accuracy) observation for a problem."""

    problem_id: str
    domain: str
    kill_score: float
    accuracy: float


def _save(fig: plt.Figure, destination: FigureDestination) -> FigureDestination:
    try:
        fig.tight_layout()
        if isinstance(destination, (str, Path)):
            fig.savefig(destination, dpi=200, bbox_inches="tight")
        else:
            fig.savefig(destination, format="png", bbox_inches="tight")
            destination.seek(0)
    finally:
        plt.close(fig)
    return destination


def _tier_points(problems: list[ProblemSummary]) -> list[tuple[float, float, str]]:
    """Mean (tokens, accuracy) per difficulty tier, sorted by token spend."""
    points: list[tuple[float, float, str]] = []
    for tier in TIER_ORDER:
        members = [p for p in problems if p.difficulty == tier]
        if not members:
            continue
        mean_tokens = sum(max(p.total_tokens, 1) for p in members) / len(members)
        mean_accuracy = sum(p.accuracy for p in members) / len(members)
        points.append((mean_tokens, mean_accuracy, tier))
    points.sort(key=lambda item: item[0])
    return points


def plot_compute_pareto(
    report: EvaluationReport,
    destination: FigureDestination,
) -> FigureDestination:
    """Token budget vs. pass-rate Pareto view across difficulty tiers.

    Per-problem scatter points are overlaid with the tier-aggregated frontier:
    tiers sorted by mean token spend, connected by a running-maximum accuracy
    staircase.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    problems = [p for p in report.problems if p.samples_total > 0]
    if not problems:
        ax.text(0.5, 0.5, "no sampled problems in report", ha="center", va="center")
        return _save(fig, destination)

    for problem in problems:
        tokens = max(problem.total_tokens, 1)
        color = _DOMAIN_COLORS.get(problem.domain, "#777777")
        ax.scatter(tokens, problem.accuracy, s=28, alpha=0.55, color=color, edgecolors="none")

    tier_points = _tier_points(problems)

    if tier_points:
        tier_points.sort(key=lambda item: item[0])
        xs = [point[0] for point in tier_points]
        ys = [point[1] for point in tier_points]
        ax.plot(
            xs,
            ys,
            linestyle="--",
            marker="o",
            color="#C44E52",
            linewidth=2.0,
            markersize=7,
            label="tier means",
            zorder=3,
        )
        for index, (x_value, y_value, tier) in enumerate(tier_points):
            ax.annotate(
                tier,
                (x_value, y_value),
                textcoords="offset points",
                xytext=(6, 8) if index % 2 == 0 else (6, -14),
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xscale("log")
    ax.set_xlabel("Token budget per problem (prompt + completion, log scale)")
    ax.set_ylabel("Pass rate (passed / sampled)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"Compute--Accuracy Pareto ({report.model_name}, strategy={report.strategy})")
    ax.grid(True, which="both", alpha=0.3)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=_DOMAIN_COLORS.get(domain, "#777"),
            label=domain,
        )
        for domain in sorted({p.domain for p in problems})
    ]
    handles.append(
        plt.Line2D([0], [0], linestyle="--", marker="o", color="#C44E52", label="tier means")
    )
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    return _save(fig, destination)


def plot_error_breakdown(
    report: EvaluationReport,
    destination: FigureDestination,
) -> FigureDestination:
    """Heatmap of failure-mode counts across domains."""
    domains = sorted({p.domain for p in report.problems})
    counts = {domain: {cat: 0 for cat in _CATEGORY_ORDER} for domain in domains}
    for problem in report.problems:
        for outcome in problem.outcomes:
            if not outcome.passed and outcome.status in counts.get(problem.domain, {}):
                counts[problem.domain][outcome.status] += 1

    fig, ax = plt.subplots(figsize=(8.0, 0.9 + 0.6 * max(len(domains), 1)))
    matrix = [[counts[domain][category] for category in _CATEGORY_ORDER] for domain in domains]
    image = ax.imshow(matrix, cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks(range(len(_CATEGORY_ORDER)), labels=_CATEGORY_ORDER, rotation=20, ha="right")
    ax.set_yticks(range(len(domains)), labels=domains if domains else ["-"])
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if value:
                ax.text(
                    col_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )
    fig.colorbar(image, ax=ax, shrink=0.85, label="failed samples")
    ax.set_title(f"Failure modes by domain ({report.model_name})")
    return _save(fig, destination)


def plot_mutation_vs_accuracy(
    points: Sequence[MutationAccuracyPoint],
    destination: FigureDestination,
) -> FigureDestination:
    """Correlation between mutation kill score and task accuracy."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    if not points:
        ax.text(0.5, 0.5, "no mutation audit data available", ha="center", va="center")
        return _save(fig, destination)

    xs = [point.kill_score for point in points]
    ys = [point.accuracy for point in points]
    for point in points:
        color = _DOMAIN_COLORS.get(point.domain, "#777777")
        ax.scatter(
            point.kill_score,
            point.accuracy,
            s=40,
            alpha=0.75,
            color=color,
            edgecolors="white",
            linewidths=0.5,
        )

    correlation: float | None = None
    if len(points) >= 2:
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
        variance_x = sum((x - mean_x) ** 2 for x in xs)
        variance_y = sum((y - mean_y) ** 2 for y in ys)
        if variance_x > 0 and variance_y > 0:
            correlation = covariance / (variance_x * variance_y) ** 0.5
            slope = covariance / variance_x
            intercept = mean_y - slope * mean_x
            x_line = [min(xs), max(xs)]
            ax.plot(
                x_line,
                [slope * x + intercept for x in x_line],
                linestyle="--",
                color="#333333",
                linewidth=1.5,
                alpha=0.8,
            )

    annotation = (
        "r unavailable (zero variance)" if correlation is None else f"Pearson r = {correlation:.3f}"
    )
    ax.set_xlabel("Mutation kill score")
    ax.set_ylabel("Task accuracy (pass rate)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Verification strength vs. model accuracy")
    ax.grid(True, alpha=0.3)
    ax.text(0.03, 0.95, annotation, transform=ax.transAxes, fontsize=9, verticalalignment="top")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=_DOMAIN_COLORS.get(domain, "#777"),
            label=domain,
        )
        for domain in sorted({p.domain for p in points})
    ]
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize=8)
    return _save(fig, destination)


def save_report_figures(
    report: EvaluationReport,
    output_dir: str | Path,
    mutation_points: Sequence[MutationAccuracyPoint] | None = None,
) -> dict[str, Path]:
    """Render all applicable figures into ``output_dir`` and return their paths."""
    directory = Path(output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    produced = {
        "compute_pareto": Path(plot_compute_pareto(report, directory / "compute_pareto.png")),
        "error_breakdown": Path(plot_error_breakdown(report, directory / "error_breakdown.png")),
    }
    if mutation_points is not None:
        produced["mutation_vs_accuracy"] = Path(
            plot_mutation_vs_accuracy(mutation_points, directory / "mutation_vs_accuracy.png")
        )
    return produced


def plot_multi_model_pareto(
    model_reports: Mapping[str, EvaluationReport],
    destination: FigureDestination,
) -> FigureDestination:
    """Overlay per-model tier frontiers on one tokens-vs-accuracy canvas.

    Each model contributes a colored tier-mean staircase; all problems from all
    models appear as a light shared scatter for context.
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    palette = plt.get_cmap("tab10")
    any_points = False

    for index, (model_name, report) in enumerate(sorted(model_reports.items())):
        problems = [p for p in report.problems if p.samples_total > 0]
        if not problems:
            continue
        any_points = True
        color = palette(index % 10)
        for problem in problems:
            ax.scatter(
                max(problem.total_tokens, 1),
                problem.accuracy,
                s=14,
                alpha=0.18,
                color=color,
                edgecolors="none",
            )
        tier_points = _tier_points(problems)
        if tier_points:
            xs = [point[0] for point in tier_points]
            ys = [point[1] for point in tier_points]
            ax.plot(
                xs,
                ys,
                linestyle="--",
                marker="o",
                color=color,
                linewidth=2.0,
                markersize=6,
                label=model_name,
                zorder=3,
            )

    if not any_points:
        ax.text(0.5, 0.5, "no sampled problems in reports", ha="center", va="center")
        return _save(fig, destination)

    ax.set_xscale("log")
    ax.set_xlabel("Token budget per problem (prompt + completion, log scale)")
    ax.set_ylabel("Pass rate (passed / sampled)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Multi-model compute--accuracy Pareto")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    return _save(fig, destination)


__all__ = [
    "MutationAccuracyPoint",
    "TIER_ORDER",
    "plot_compute_pareto",
    "plot_error_breakdown",
    "plot_mutation_vs_accuracy",
    "plot_multi_model_pareto",
    "save_report_figures",
]
