"""Tests for Hugging Face Hub publishing with a mocked API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.exporters.hf_dataset import export_hf_parquet
from src.exporters.hf_publisher import (
    HfPublishError,
    build_dataset_card,
    publish_dataset,
)
from src.exporters.jsonl import export_batch, make_batch
from src.generators.array_invariants import ArrayInvariantsGenerator
from src.generators.graph_invariants import GraphInvariantsGenerator
from src.generators.state_machine import StateMachineGenerator


class RecordingApi:
    """Minimal HfApi double capturing repo + upload calls."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.created: list[tuple[str, bool]] = []
        self.uploads: dict[str, bytes] = {}

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> str:
        assert repo_type == "dataset"
        assert exist_ok is True
        self.created.append((repo_id, private))
        return f"https://huggingface.co/datasets/{repo_id}"

    def upload_file(
        self, *, path_or_fileobj: bytes, path_in_repo: str, repo_id: str, repo_type: str
    ) -> str:
        self.uploads[path_in_repo] = path_or_fileobj
        return f"uploaded:{path_in_repo}"


@pytest.fixture(scope="module")
def problems() -> list:
    return [
        ArrayInvariantsGenerator(difficulty="easy").generate(0),
        ArrayInvariantsGenerator(difficulty="hard").generate(1),
        GraphInvariantsGenerator(difficulty="medium", variants=["dag_reachability"]).generate(2),
        StateMachineGenerator(difficulty="hard", variants=["dfa_string_acceptance"]).generate(3),
    ]


class TestDatasetCard:
    def test_card_contains_yaml_frontmatter_and_tables(self, problems: list) -> None:
        card = build_dataset_card(problems, dataset_name="proceval-test")
        assert card.startswith("---\n")
        assert "license: mit" in card
        assert "size_category: n<1K" in card
        assert "# proceval-test" in card
        assert "| arrays | 2 |" in card
        assert "| graphs | 1 |" in card
        assert "| automata | 1 |" in card
        assert "| easy | 1 |" in card
        assert "| hard | 2 |" in card
        assert "| medium | 1 |" in card

    def test_card_documents_verification_guarantees(self, problems: list) -> None:
        card = build_dataset_card(problems, dataset_name="x")
        for guarantee in ("Satisfiability", "Uniqueness", "Oracle agreement", "100% AST"):
            assert guarantee in card

    def test_card_lists_data_fields(self, problems: list) -> None:
        card = build_dataset_card(problems, dataset_name="x")
        for column in (
            "id",
            "domain",
            "difficulty",
            "prompt",
            "canonical_solution",
            "test_cases",
            "entry_point",
        ):
            assert f"`{column}`" in card


class TestPublishDataset:
    def test_uploads_card_jsonl_and_parquet(self, problems: list) -> None:
        holder: dict[str, RecordingApi] = {}

        def factory(token: str | None = None) -> RecordingApi:
            api = RecordingApi(token=token)
            holder["api"] = api
            return api

        url = publish_dataset(
            problems,
            repo_id="user/proceval-test",
            private=True,
            token="hf_test_token",
            dataset_name="proceval-test",
            api_factory=factory,
        )

        api = holder["api"]
        assert url == "https://huggingface.co/datasets/user/proceval-test"
        assert api.token == "hf_test_token"
        assert api.created == [("user/proceval-test", True)]
        assert set(api.uploads) == {
            "README.md",
            "data/train.jsonl",
            "data/train-00000-of-00001.parquet",
        }
        card_text = api.uploads["README.md"].decode("utf-8")
        assert "formally verified" in card_text
        first_record = json.loads(api.uploads["data/train.jsonl"].decode().splitlines()[0])
        assert first_record["verification"]["unique"] is True

    def test_public_upload_and_empty_token(self, problems: list) -> None:
        api = RecordingApi()
        publish_dataset(
            problems,
            repo_id="user/public-set",
            api_factory=lambda token=None: api,
        )
        assert api.created == [("user/public-set", False)]
        assert api.token is None

    def test_empty_dataset_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            publish_dataset([], repo_id="user/x", api_factory=lambda token=None: RecordingApi())

    def test_missing_hub_dependency_message(
        self, problems: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        original_import = builtins.__import__

        def fake_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "huggingface_hub":
                raise ImportError("no huggingface_hub")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(HfPublishError, match="proceval\\[hf\\]"):
            publish_dataset(problems, repo_id="user/x", api_factory=None)

    def test_published_artifacts_match_local_export(self, problems: list, tmp_path: Path) -> None:
        api = RecordingApi()
        publish_dataset(problems, repo_id="user/parity", api_factory=lambda token=None: api)
        local_jsonl = export_batch(
            make_batch(domain="multi", generator_name="g", problems=problems, batch_id="b"),
            tmp_path / "local.jsonl",
        )

        def problem_payloads(raw: bytes) -> list[dict]:
            rows = [json.loads(line) for line in raw.decode().splitlines() if line]
            for row in rows:  # batch envelope fields legitimately differ
                row.pop("batch_id", None)
                row.pop("created_at", None)
                row.pop("generator_name", None)
            return rows

        assert problem_payloads(api.uploads["data/train.jsonl"]) == problem_payloads(
            local_jsonl.read_bytes()
        )
        export_hf_parquet(problems, tmp_path / "local_parquet")
        local_parquet = tmp_path / "local_parquet" / "train-00000-of-00001.parquet"
        assert api.uploads["data/train-00000-of-00001.parquet"] == local_parquet.read_bytes()
