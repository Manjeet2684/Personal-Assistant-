import pytest

from scripts.benchmark_onnx import percentile, summarize


def test_percentile_uses_nearest_rank():
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == 40.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 20.0


def test_percentile_rejects_empty_samples_and_invalid_percent():
    with pytest.raises(ValueError, match="at least one sample"):
        percentile([], 95)
    with pytest.raises(ValueError, match="must be in"):
        percentile([1.0], 0)


def test_summarize_reports_sample_count_and_distribution():
    assert summarize([1.0, 2.0, 3.0, 4.0]) == {
        "samples": 4,
        "min_ms": 1.0,
        "median_ms": 2.5,
        "p95_ms": 4.0,
        "max_ms": 4.0,
    }


def test_summarize_rejects_empty_samples():
    with pytest.raises(ValueError, match="empty sample"):
        summarize([])
