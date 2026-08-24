"""Direct Hugging Face Hub publishing with auto-generated dataset cards.

Uploads a generated dataset as a Hub dataset repository containing:

* ``README.md``          -- a standard dataset card (domain breakdowns, difficulty
                            distribution, formal verification guarantees)
* ``data/train.jsonl``   -- one verified problem per line
* ``data/train.parquet`` -- the same records in Parquet form

Requires the optional ``hf`` extra (``huggingface_hub``, ``pandas``,
``pyarrow``). All Hub interaction goes through an injectable API factory so
tests can mock uploads without network access.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.core.schema import DifficultyLevel, VerifiedProblem

GENERATOR_VERSION = "proceval/0.1.0"


class HfApiLike(Protocol):
    """Structural subset of ``huggingface_hub.HfApi`` used for publishing."""

    def create_repo(
        self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool
    ) -> Any: ...

    def upload_file(
        self,
        *,
        path_or_fileobj: bytes,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
    ) -> Any: ...


class HfPublishError(RuntimeError):
    """Raised when the Hub client or its dependencies are unavailable."""


def _default_api_factory(token: str | None) -> HfApiLike:
    try:
        from huggingface_hub import HfApi
    except ImportError as error:  # pragma: no cover - depends on env
        raise HfPublishError(
            'Hub publishing requires huggingface_hub; install with pip install "proceval[hf]"'
        ) from error
    api: HfApiLike = HfApi(token=token)
    return api


def _counter_table(counter: Counter[str], order: Sequence[str]) -> str:
    lines = ["| Value | Problems |", "| ----- | -------- |"]
    for key in order:
        if counter.get(key):
            lines.append(f"| {key} | {counter[key]} |")
    return "\n".join(lines)


def build_dataset_card(
    problems: Sequence[VerifiedProblem],
    *,
    dataset_name: str,
    base_seed: int | None = None,
) -> str:
    """Render a standard Hub dataset card with YAML frontmatter.

    The card documents domain breakdowns, difficulty distributions, the formal
    verification guarantees, and the data schema.
    """
    domain_counts: Counter[str] = Counter(p.spec.domain for p in problems)
    difficulty_counts: Counter[str] = Counter(p.spec.difficulty.value for p in problems)
    variant_counts: Counter[str] = Counter(p.spec.variant for p in problems)

    size_category = "n<1K" if len(problems) < 1000 else "1K<n<10K"
    tier_order = [tier.value for tier in DifficultyLevel]
    domain_order = sorted(domain_counts)

    domain_table = _counter_table(domain_counts, domain_order)
    difficulty_table = _counter_table(difficulty_counts, tier_order)
    variant_rows = "\n".join(
        f"| {name} | {count} |" for name, count in sorted(variant_counts.items())
    )
    created = datetime.now(UTC).date().isoformat()
    seed_note = str(base_seed) if base_seed is not None else "per-split deterministic seeds"

    return f"""---
license: mit
task_categories:
- text-generation
- question-answering
language:
- en
tags:
- code
- benchmark
- formal-methods
- z3
- procedural-generation
- program-synthesis
size_category: {size_category}
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---

# {dataset_name}

A formally verified benchmark of {len(problems)} algorithmic problems generated
by `proceval` ({GENERATOR_VERSION}). Every instance satisfies machine-checked
proof obligations produced with the Z3 SMT solver at generation time.

## Composition

### Domains

{domain_table}

### Difficulty distribution

{difficulty_table}

### Variants

| Variant | Problems |
| ------- | -------- |
{variant_rows}

## Formal verification guarantees

- **Satisfiability.** Z3 proves the declarative encoding of each task admits at
  least one solution (`status == "sat"`).
- **Uniqueness.** Z3 proves the answer is unique by model exclusion: blocking
  the witness model renders the system unsatisfiable (`unique == true`).
- **Oracle agreement.** The Z3 witness is cross-checked against an independent
  brute-force oracle for every problem.
- **Mutation-verified references.** Reference solutions achieve a 100% AST
  mutation kill rate against their test suites (comparison flips, boundary
  arithmetic, boolean flags).
- **Determinism.** Identical seeds reproduce byte-identical problem payloads
  (excluding solver timing metadata).

## Data fields

| Column | Type | Description |
| ------ | ---- | ----------- |
| `id` | string | Stable content-hash identifier. |
| `domain` | string | Generator domain (`arrays`, `graphs`, `automata`). |
| `difficulty` | string | Difficulty tier (`easy`, `medium`, `hard`, `extreme`). |
| `variant` | string | Task variant within the domain. |
| `prompt` | string | Ready-to-use model prompt embedding the task and input JSON. |
| `canonical_solution` | string | Mutation-audited reference solution. |
| `test_cases` | string | JSON list of `{{input, expected_output}}` pairs. |
| `entry_point` | string | Canonical `solve_*` entry-point name. |
| `answer` | integer | The Z3-proven unique answer. |
| `verification_status` | string | Formal verification status (always `sat`). |

## Generation

- Tool: `{GENERATOR_VERSION}`
- Base seed: {seed_note}
- Generated: {created}
"""


def publish_dataset(
    problems: Sequence[VerifiedProblem],
    *,
    repo_id: str,
    private: bool = False,
    token: str | None = None,
    dataset_name: str = "proceval-dataset",
    base_seed: int | None = None,
    api_factory: Any = None,
) -> str:
    """Create/update a Hub dataset repo with card + JSONL + Parquet artifacts.

    Returns the repository URL. ``api_factory`` is injectable for tests; by
    default it constructs ``huggingface_hub.HfApi``.
    """
    if not problems:
        raise ValueError("cannot publish an empty dataset")
    factory = api_factory if api_factory is not None else _default_api_factory
    api: HfApiLike = factory(token=token)

    card = build_dataset_card(problems, dataset_name=dataset_name, base_seed=base_seed)

    from src.exporters.hf_dataset import export_hf_parquet
    from src.exporters.jsonl import export_batch, make_batch

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="proceval-hf-") as tmp:
        staging = Path(tmp)
        jsonl_path = export_batch(
            make_batch(
                domain="multi",
                generator_name=dataset_name,
                problems=list(problems),
                batch_id=repo_id.replace("/", "-"),
            ),
            staging / "train.jsonl",
        )
        parquet_path = export_hf_parquet(problems, staging / "parquet")

        uploads = {
            "README.md": card.encode("utf-8"),
            "data/train.jsonl": jsonl_path.read_bytes(),
            "data/train-00000-of-00001.parquet": parquet_path.read_bytes(),
        }
        for path_in_repo, blob in uploads.items():
            api.upload_file(
                path_or_fileobj=blob,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
            )

    return f"https://huggingface.co/datasets/{repo_id}"


__all__ = ["HfPublishError", "build_dataset_card", "publish_dataset"]
