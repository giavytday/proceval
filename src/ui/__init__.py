"""Interactive UI package (Streamlit dashboard)."""

from __future__ import annotations

from src.ui.app import (
    constraint_rows,
    error_matrix,
    leaderboard_rows,
    load_problems,
    load_report,
    mutant_diffs,
    passk_rows,
    problem_options,
    run_kill_log,
    test_case_preview,
)

__all__ = [
    "constraint_rows",
    "error_matrix",
    "leaderboard_rows",
    "load_problems",
    "load_report",
    "mutant_diffs",
    "passk_rows",
    "problem_options",
    "run_kill_log",
    "test_case_preview",
]
