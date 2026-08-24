"""Tests for the zero-config demo (output buffering via rich Console(record=True))."""

from __future__ import annotations

from rich.console import Console

from src.demo import run_demo


def buffered_demo(**kwargs: object) -> str:
    console = Console(record=True, width=160, file=open("/dev/null", "w"))  # noqa: SIM115 -- Console must own the sink
    run_demo(console, **kwargs)  # type: ignore[arg-type]
    return console.export_text()


class TestDemoTranscript:
    def test_transcript_covers_all_four_stages(self) -> None:
        transcript = buffered_demo(seed=7)
        assert "1. Synthesized" in transcript
        assert "2. Z3 formal proof of uniqueness" in transcript
        assert "3. AST mutation kill log" in transcript
        assert "4. Mock evaluation" in transcript

    def test_transcript_shows_uniqueness_proof(self) -> None:
        transcript = buffered_demo(seed=7)
        assert "sat" in transcript
        assert "unsat -> uniqueness PROVEN" in transcript
        assert "model exclusion clause" in transcript

    def test_transcript_shows_full_mutation_kill(self) -> None:
        transcript = buffered_demo(seed=7)
        assert "100% kill rate" in transcript
        assert "SURVIVED" not in transcript

    def test_transcript_shows_passk_table_and_tokens(self) -> None:
        transcript = buffered_demo(seed=7)
        assert "Unbiased Pass@k" in transcript
        assert "100.0%" in transcript
        assert "tokens: prompt=" in transcript
        # prompt tokens strictly dominate completion tokens for the mock replay
        prompt_line = next(line for line in transcript.splitlines() if "tokens: prompt=" in line)
        prompt_part = prompt_line.split("prompt=")[1].split(" ")[0].replace(",", "")
        completion_part = prompt_line.split("completion=")[1].split(" ")[0].replace(",", "")
        assert int(prompt_part) > int(completion_part) > 0

    def test_seed_changes_the_synthesized_problem(self) -> None:
        first = buffered_demo(seed=7)
        second = buffered_demo(seed=8)
        first_id = next(line for line in first.splitlines() if "1. Synthesized" in line)
        second_id = next(line for line in second.splitlines() if "1. Synthesized" in line)
        assert first_id != second_id

    def test_summary_is_programmatically_consistent(self) -> None:
        console = Console(record=True, width=160, file=open("/dev/null", "w"))  # noqa: SIM115 -- Console must own the sink
        summary = run_demo(console, seed=7)
        assert summary.z3_unique is True
        assert summary.kill_score == 1.0
        assert summary.mutants_killed == summary.mutants_total
        assert summary.mutants_total >= 1
        assert summary.samples_passed == summary.samples
        assert summary.pass_at_1 == 1.0
