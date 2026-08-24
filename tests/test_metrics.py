"""Unit tests for evaluation metrics (unbiased Pass@k, latencies, taxonomy)."""

from __future__ import annotations

import pytest

from src.eval.metrics import (
    ErrorCategory,
    LatencySummary,
    ProblemSummary,
    SampleOutcome,
    aggregate_pass_at_k,
    percentile,
    unbiased_pass_at_k,
)


class TestUnbiasedPassAtK:
    def test_known_values_match_combinatorics(self) -> None:
        assert unbiased_pass_at_k(n=4, c=0, k=1) == pytest.approx(0.0)
        assert unbiased_pass_at_k(n=4, c=4, k=4) == pytest.approx(1.0)
        assert unbiased_pass_at_k(n=4, c=2, k=1) == pytest.approx(1 - 2 / 4)
        # n=4, c=2, k=2: 1 - C(2,2)/C(4,2) = 1 - 1/6
        assert unbiased_pass_at_k(n=4, c=2, k=2) == pytest.approx(1.0 - 1.0 / 6.0)
        # n=5, c=2, k=3: 1 - C(3,3)/C(5,3) = 1 - 1/10
        assert unbiased_pass_at_k(n=5, c=2, k=3) == pytest.approx(0.9)
        # n=3, c=1, k=2: 1 - C(2,2)/C(3,2) = 1 - 1/3
        assert unbiased_pass_at_k(n=3, c=1, k=2) == pytest.approx(1.0 - 1.0 / 3.0)

    def test_all_correct_gives_one_for_any_k(self) -> None:
        for k in range(1, 6):
            assert unbiased_pass_at_k(n=5, c=5, k=k) == pytest.approx(1.0)

    def test_none_correct_gives_zero_only_for_valid_subsets(self) -> None:
        assert unbiased_pass_at_k(n=5, c=0, k=1) == pytest.approx(0.0)
        assert unbiased_pass_at_k(n=5, c=0, k=5) == pytest.approx(0.0)

    def test_monotone_increasing_in_k(self) -> None:
        previous = -1.0
        for k in range(1, 7):
            value = unbiased_pass_at_k(n=6, c=2, k=k)
            assert value >= previous
            previous = value
        assert unbiased_pass_at_k(n=6, c=2, k=5) == pytest.approx(1.0)

    def test_invalid_arguments_raise(self) -> None:
        with pytest.raises(ValueError):
            unbiased_pass_at_k(n=4, c=1, k=0)
        with pytest.raises(ValueError):
            unbiased_pass_at_k(n=4, c=1, k=5)
        with pytest.raises(ValueError):
            unbiased_pass_at_k(n=0, c=0, k=1)
        with pytest.raises(ValueError):
            unbiased_pass_at_k(n=4, c=5, k=1)
        with pytest.raises(ValueError):
            unbiased_pass_at_k(n=4, c=-1, k=1)


class TestAggregation:
    def test_aggregate_averages_eligible_problems_only(self) -> None:
        perfect = ProblemSummary(
            problem_id="p1",
            domain="arrays",
            variant="v",
            difficulty="easy",
            samples_total=4,
            passed_count=4,
        )
        half = ProblemSummary(
            problem_id="p2",
            domain="arrays",
            variant="v",
            difficulty="easy",
            samples_total=4,
            passed_count=2,
        )
        aggregated = aggregate_pass_at_k([perfect, half], ks=[1, 2])
        assert aggregated["1"] == pytest.approx((1.0 + 0.5) / 2)
        assert aggregated["2"] == pytest.approx((1.0 + (1 - 1 / 6)) / 2)

    def test_aggregate_skips_problems_with_too_few_samples(self) -> None:
        tiny = ProblemSummary(
            problem_id="tiny",
            domain="arrays",
            variant="v",
            difficulty="easy",
            samples_total=1,
            passed_count=1,
        )
        aggregated = aggregate_pass_at_k([tiny], ks=[1, 3])
        assert aggregated["1"] == pytest.approx(1.0)
        assert "3" not in aggregated


class TestPercentilesAndLatency:
    def test_percentile_interpolation(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        assert percentile(values, 0.0) == pytest.approx(10.0)
        assert percentile(values, 0.5) == pytest.approx(25.0)
        assert percentile(values, 1.0) == pytest.approx(40.0)
        assert percentile([], 0.5) == 0.0
        with pytest.raises(ValueError):
            percentile(values, 1.5)

    def test_latency_summary_statistics(self) -> None:
        summary = LatencySummary.from_values([4.0, 1.0, 3.0, 2.0])
        assert summary.count == 4
        assert summary.mean_ms == pytest.approx(2.5)
        assert summary.min_ms == pytest.approx(1.0)
        assert summary.max_ms == pytest.approx(4.0)
        empty = LatencySummary.from_values([])
        assert empty.count == 0
        assert empty.p95_ms == 0.0


class TestOutcomeModels:
    def test_sample_outcome_properties(self) -> None:
        passed = SampleOutcome(index=0)
        failed = SampleOutcome(index=1, status=ErrorCategory.TIMEOUT.value)
        assert passed.passed is True
        assert passed.error_category is None
        assert failed.passed is False
        assert failed.error_category is ErrorCategory.TIMEOUT

    def test_problem_summary_pass_at_k(self) -> None:
        summary = ProblemSummary(
            problem_id="p",
            domain="d",
            variant="v",
            difficulty="medium",
            samples_total=3,
            passed_count=2,
            outcomes=[
                SampleOutcome(index=0),
                SampleOutcome(index=1),
                SampleOutcome(index=2, status=ErrorCategory.ASSERTION_FAIL.value),
            ],
        )
        assert summary.pass_at_k(1) == pytest.approx(2 / 3)
