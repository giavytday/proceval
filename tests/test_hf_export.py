"""Unit tests for the Hugging Face dataset exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.exporters.hf_dataset import (
    REQUIRED_COLUMNS,
    entry_point_for,
    export_hf_parquet,
    problem_to_record,
    problems_to_records,
)
from src.generators.array_invariants import ArrayInvariantsGenerator
from src.generators.graph_invariants import GraphInvariantsGenerator


@pytest.fixture(scope="module")
def problems() -> list:
    arrays = ArrayInvariantsGenerator(difficulty="hard", variants=["equilibrium_index"])
    graphs = GraphInvariantsGenerator(difficulty="easy", variants=["dag_reachability"])
    return [arrays.generate(0), graphs.generate(1)]


class TestRecords:
    def test_record_contains_required_columns(self, problems: list) -> None:
        records = problems_to_records(problems)
        assert len(records) == 2
        for record in records:
            for column in REQUIRED_COLUMNS:
                assert column in record
                assert record[column] is not None

    def test_entry_point_is_sanitized_identifier(self, problems: list) -> None:
        first, second = (entry_point_for(problem) for problem in problems)
        assert first == "solve_arrays_equilibrium_index"
        assert second == "solve_graphs_dag_reachability"
        for name in (first, second):
            assert name.isidentifier()

    def test_test_cases_column_round_trips_through_json(self, problems: list) -> None:
        record = problem_to_record(problems[0])
        parsed = json.loads(record["test_cases"])
        assert isinstance(parsed, list) and parsed
        assert parsed[0]["expected_output"] == problems[0].test_cases[0].expected_output

    def test_prompt_and_difficulty_flow_into_record(self, problems: list) -> None:
        record = problem_to_record(problems[0])
        assert record["difficulty"] == "hard"
        assert f"# problem_id: {record['id']}" in record["prompt"]
        assert "definitely_broken" not in record["canonical_solution"]


class TestParquetExport:
    def test_parquet_round_trip(self, problems: list, tmp_path: Path) -> None:
        pandas = pytest.importorskip("pandas")
        parquet_path = export_hf_parquet(problems, tmp_path / "hf_export")

        frame = pandas.read_parquet(parquet_path)
        assert len(frame) == 2
        for column in REQUIRED_COLUMNS:
            assert column in frame.columns
        assert list(frame["id"]) == [problem.spec.id for problem in problems]
        infos = json.loads((parquet_path.parent / "dataset_infos.json").read_text())
        assert infos["num_rows"] == 2

    def test_export_creates_nested_directories(self, problems: list, tmp_path: Path) -> None:
        pytest.importorskip("pandas")
        target = tmp_path / "deep" / "nested" / "out"
        parquet_path = export_hf_parquet(problems, target)
        assert parquet_path.exists()
