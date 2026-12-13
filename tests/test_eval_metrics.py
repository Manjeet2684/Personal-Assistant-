from scripts.eval_retrieval import ranking_metrics


def test_ranking_metrics_reward_first_position():
    assert ranking_metrics(["expected.md", "other.md"], ["expected.md"]) == (
        1, 1.0, 1.0
    )


def test_ranking_metrics_reports_reciprocal_rank_for_later_match():
    assert ranking_metrics(["other.md", "expected.md"], ["expected.md"]) == (
        0, 0.5, 1.0
    )


def test_ranking_metrics_handles_multiple_expected_sources():
    hit1, reciprocal_rank, recall = ranking_metrics(
        ["first.md", "unrelated.md", "second.md"],
        ["first.md", "second.md"],
    )

    assert hit1 == 1
    assert reciprocal_rank == 1.0
    assert recall == 1.0


def test_ranking_metrics_reports_missing_sources():
    assert ranking_metrics(["other.md"], ["expected.md"]) == (0, 0.0, 0.0)
