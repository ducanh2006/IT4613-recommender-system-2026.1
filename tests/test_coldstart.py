from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.recommender.hybrid.cascade import cascade_candidates  # noqa: F401
from scripts.coldstart import (
    COLDSTART_COLUMNS,
    COLD_KS,
    _router_metrics,
    build_history_cut,
    select_cohort,
)
from tests.conftest import make_dataset


def _split():
    from evaluation.splits import build_split
    from backend.app.recommender.experiment import split_kwargs

    return build_split(make_dataset(20, 20, 10), **split_kwargs())


def test_select_cohort_is_deterministic_and_seeded():
    split = _split()
    first = select_cohort(split.train, size=3, seed=7)
    second = select_cohort(split.train, size=3, seed=7)
    assert first == second
    assert len(first) == 3
    counts = split.train.ratings.groupby("user_id").size()
    assert all(int(counts[user]) >= 5 for user in first)


def test_history_cut_zero_removes_cohort_and_keeps_others():
    split = _split()
    cohort = select_cohort(split.train, size=3, seed=7)
    reduced = build_history_cut(split.train, cohort, 0)
    assert not set(reduced.ratings["user_id"]).intersection(cohort)
    others = set(split.train.ratings["user_id"]) - set(cohort)
    assert set(reduced.ratings["user_id"]) == others
    assert reduced.id_map.item_ids == split.train.id_map.item_ids
    assert reduced.item_features is split.train.item_features


def test_history_cut_keeps_last_k_items():
    split = _split()
    cohort = select_cohort(split.train, size=3, seed=7)
    reduced = build_history_cut(split.train, cohort, 3)
    counts = reduced.ratings.groupby("user_id").size()
    for user in cohort:
        assert int(counts.get(user, 0)) <= 3
    assert reduced.id_map.item_ids == split.train.id_map.item_ids


def test_router_metrics_all_zero_is_not_informative():
    users = [1, 2]
    per_user = {
        name: pd.Series({1: 0.0, 2: 0.0})
        for name in ("popularity", "content_based", "knowledge_based", "lightgcn", "sasrec", "hybrid_3tier")
    }
    metrics = _router_metrics(per_user, users, k=3, threshold=5)
    assert metrics["hybrid_vs_best_base_hit_rate_all"] == 1.0
    assert np.isnan(metrics["hybrid_vs_best_base_hit_rate_informative"])
    assert metrics["n_informative"] == 0


def test_router_metrics_uses_base_oracle_only():
    users = [1, 2]
    per_user = {
        "popularity": pd.Series({1: 0.1, 2: 0.0}),
        "content_based": pd.Series({1: 0.2, 2: 0.0}),
        "knowledge_based": pd.Series({1: 0.3, 2: 0.0}),
        "lightgcn": pd.Series({1: 0.4, 2: 0.0}),
        "sasrec": pd.Series({1: 0.5, 2: 0.0}),
        "hybrid_3tier": pd.Series({1: 0.6, 2: 0.0}),
    }
    metrics = _router_metrics(per_user, users, k=3, threshold=5)
    assert metrics["hybrid_vs_best_base_hit_rate_all"] == 1.0
    assert metrics["n_informative"] == 1
