"""Hugging Face ``datasets`` export: standard columns, Parquet output.

Produces records with the columns expected by code-evaluation datasets
(``id``, ``domain``, ``difficulty``, ``prompt``, ``canonical_solution``,
``test_cases``, ``entry_point``) plus a few proceval-specific extras. Parquet
serialization requires the optional ``hf`` extra (``pandas`` + ``pyarrow``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.core.schema import VerifiedProblem

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "domain",
    "difficulty",
    "prompt",
    "canonical_solution",
    "test_cases",
    "entry_point",
)


class HfExportError(RuntimeError):
    """Raised when optional HF serialization dependencies are missing."""


def entry_point_for(problem: VerifiedProblem) -> str:
    """Deterministic ``solve_*`` entry-point name for a problem's variant."""
    slug = re.sub(r"[^a-z0-9]+", "_", problem.spec.variant.lower()).strip("_")
    return f"solve_{problem.spec.domain}_{slug}"


def problem_to_record(
    problem: VerifiedProblem,
    *,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Convert one verified problem into an HF-ready record."""
    from src.eval.runner import build_prompt

    test_cases = [
        {
            "input": test_case.input,
            "expected_output": test_case.expected_output,
        }
        for test_case in problem.test_cases
    ]
    return {
        "id": problem.spec.id,
        "domain": problem.spec.domain,
        "difficulty": (
            problem.spec.difficulty.value
            if hasattr(problem.spec.difficulty, "value")
            else str(problem.spec.difficulty)
        ),
        "variant": problem.spec.variant,
        "prompt": prompt if prompt is not None else build_prompt(problem),
        "canonical_solution": problem.spec.reference_solution,
        "test_cases": json.dumps(test_cases, sort_keys=True),
        "entry_point": entry_point_for(problem),
        "answer": problem.test_cases[0].expected_output if problem.test_cases else None,
        "verification_status": problem.verification.status,
    }


def problems_to_records(problems: Sequence[VerifiedProblem]) -> list[dict[str, Any]]:
    """Convert many problems, preserving order."""
    return [problem_to_record(problem) for problem in problems]


def _require_pandas():
    try:
        import pandas
    except ImportError as error:  # pragma: no cover - depends on env
        raise HfExportError(
            'Parquet export requires pandas and pyarrow; install with pip install "proceval[hf]"'
        ) from error
    return pandas


def export_hf_parquet(problems: Sequence[VerifiedProblem], output_dir: str | Path) -> Path:
    """Write problems as a single Parquet shard plus a metadata sidecar.

    Returns the path of the written ``.parquet`` file.
    """
    pandas = _require_pandas()
    directory = Path(output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    records = problems_to_records(problems)
    frame = pandas.DataFrame.from_records(
        records,
        columns=list(REQUIRED_COLUMNS)
        + [
            "variant",
            "answer",
            "verification_status",
        ],
    )
    parquet_path = directory / "train-00000-of-00001.parquet"
    frame.to_parquet(parquet_path, index=False)

    metadata = {
        "num_rows": len(records),
        "columns": list(frame.columns),
        "features": {column: "string" for column in frame.columns},
        "generator": "proceval",
    }
    (directory / "dataset_infos.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return parquet_path


__all__ = [
    "HfExportError",
    "REQUIRED_COLUMNS",
    "entry_point_for",
    "export_hf_parquet",
    "problem_to_record",
    "problems_to_records",
]
