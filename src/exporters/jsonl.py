"""Evaluation dataset serialization to and from JSONL files."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.core.schema import BenchmarkBatch, VerifiedProblem, utcnow

_BATCH_ONLY_KEYS = ("batch_id", "generator_name", "created_at")


def iter_batch_records(batch: BenchmarkBatch) -> Iterator[dict[str, Any]]:
    """Yield one JSON-serializable record per problem in ``batch``."""
    for problem in batch.problems:
        yield {
            "batch_id": batch.batch_id,
            "generator_name": batch.generator_name,
            "created_at": batch.created_at.isoformat(),
            **problem.model_dump(mode="json"),
        }


def export_batch(batch: BenchmarkBatch, output_path: str | Path) -> Path:
    """Write ``batch`` as JSONL (one verified problem per line) and return the path.

    Parent directories are created as needed; existing files are overwritten.
    """
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in iter_batch_records(batch):
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False))
            handle.write("\n")
    return path


def load_dataset(path: str | Path) -> list[VerifiedProblem]:
    """Parse a JSONL dataset previously written by :func:`export_batch`.

    Raises:
        ValueError: If any line is not a valid serialized :class:`VerifiedProblem`.
        FileNotFoundError: If ``path`` does not exist.
    """
    dataset_path = Path(path).expanduser()
    problems: list[VerifiedProblem] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                for key in _BATCH_ONLY_KEYS:
                    record.pop(key, None)
                problems.append(VerifiedProblem.model_validate(record))
            except Exception as error:
                message = f"invalid dataset record at line {line_number}: {error}"
                raise ValueError(message) from error
    return problems


def make_batch(
    *,
    domain: str,
    generator_name: str,
    problems: list[VerifiedProblem],
    batch_id: str,
) -> BenchmarkBatch:
    """Assemble a :class:`BenchmarkBatch` with a fresh UTC timestamp."""
    return BenchmarkBatch(
        batch_id=batch_id,
        domain=domain,
        generator_name=generator_name,
        created_at=utcnow(),
        problems=problems,
    )


__all__ = ["export_batch", "iter_batch_records", "load_dataset", "make_batch"]
