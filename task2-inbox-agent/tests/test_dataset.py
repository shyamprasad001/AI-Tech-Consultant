"""Tests verifying dataset size, category balance, metadata completeness, and dev/eval split."""

from __future__ import annotations

from collections import Counter

from inbox_agent.dataset import (
    get_all_emails,
    get_dataset_stats,
    get_dev_emails,
    get_eval_emails,
)
from inbox_agent.schemas import DatasetSplit, EmailCategory, RiskLevel


def test_dataset_has_over_50_balanced_emails_and_disjoint_dev_eval_splits() -> None:
    all_emails = get_all_emails()
    dev_emails = get_dev_emails()
    eval_emails = get_eval_emails()
    stats = get_dataset_stats()

    assert len(all_emails) >= 50
    assert len(all_emails) == 56
    assert len(dev_emails) == 35
    assert len(eval_emails) == 21
    assert stats["total"] == 56

    # Unique IDs and strictly disjoint dev vs eval sets
    all_ids = [e.id for e in all_emails]
    assert len(all_ids) == len(set(all_ids))
    dev_ids = {e.id for e in dev_emails}
    eval_ids = {e.id for e in eval_emails}
    assert dev_ids.isdisjoint(eval_ids)

    # Every category present in both dev and held-out eval splits
    cat_counts = Counter(e.category for e in all_emails)
    for cat in EmailCategory:
        assert cat_counts[cat] == 8
        assert sum(1 for e in dev_emails if e.category == cat) == 5
        assert sum(1 for e in eval_emails if e.category == cat) == 3

    # Ensure both low-risk and high/critical-risk + escalation cases exist
    assert any(e.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL} for e in eval_emails)
    assert any(e.expect_escalation is True for e in eval_emails)
    assert any(e.expect_escalation is False for e in eval_emails)
    assert all(e.split == DatasetSplit.DEV for e in dev_emails)
    assert all(e.split == DatasetSplit.EVAL for e in eval_emails)
