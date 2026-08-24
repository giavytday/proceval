"""Analytics engine: Pareto plots, failure heatmaps, and verification correlations."""

from __future__ import annotations

from src.analytics.plots import (
    TIER_ORDER,
    MutationAccuracyPoint,
    plot_compute_pareto,
    plot_error_breakdown,
    plot_mutation_vs_accuracy,
    save_report_figures,
)

__all__ = [
    "MutationAccuracyPoint",
    "TIER_ORDER",
    "plot_compute_pareto",
    "plot_error_breakdown",
    "plot_mutation_vs_accuracy",
    "save_report_figures",
]
