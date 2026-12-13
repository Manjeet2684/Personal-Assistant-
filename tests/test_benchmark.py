import pytest

from scripts.benchmark import percentile, summarize


def test_percentile_uses_nearest_rank():
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == 40.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 20.0


def test_percentile_rejects_empty_samples_and_invalid_percent():
    with pytest.raises(ValueError, match="at least one sample"):
        percentile([], 95)
    with pytest.raises(ValueError, match="must be in"):
        percentile([1.0], 0)


def test_summarize_reports_sample_count_and_distribution():
    result = summarize([1.0, 2.0, 3.0, 4.0])

    assert result == {
        "samples": 4,
        "min_ms": 1.0,
        "median_ms": 2.5,
        "p95_ms": 4.0,
        "max_ms": 4.0,
    }
