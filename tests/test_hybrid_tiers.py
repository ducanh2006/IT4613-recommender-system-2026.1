from __future__ import annotations

import numpy as np
import pytest

from backend.app.recommender.contracts import (
    RecommendationConstraints,
    RecommendationMode,
    RecommendationRequest,
)
from backend.app.recommender.hybrid.switching import select_path
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.hybrid.weighted import combine
from tests.conftest import make_dataset


@pytest.mark.parametrize(
    "n_train,expected",
    [(0, "cold_kb"), (1, "sparse_cb"), (4, "sparse_cb"), (5, "full"), (6, "full")],
)
def test_select_path_boundaries(n_train, expected):
    assert select_path(n_train) == expected


def test_combine_averages_normalized_modules():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([3.0, 2.0, 1.0])
    combined = combine({"cf": a, "cb": b}, {"cf": 0.5, "cb": 0.5})
    assert np.allclose(combined, [0.5, 0.5, 0.5])


def test_combine_handles_zero_variance_module():
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([1.0, 2.0, 3.0])
    combined = combine({"cf": a, "cb": b}, {"cf": 0.5, "cb": 0.5})
    # min_max of constant vector is 1.0 for all entries
    assert np.allclose(combined, [0.5, 0.75, 1.0])


def test_combine_renormalizes_when_module_missing():
    a = np.array([1.0, 2.0, 3.0])
    combined = combine({"cf": a}, {"cf": 0.5, "seq": 0.5})
    assert np.allclose(combined, [0.0, 0.5, 1.0])


def test_combine_empty_returns_empty():
    assert combine({}, {"cf": 1.0}).shape == (0,)


def build_hybrid():
    model = HybridRecommender(beta=(0.4, 0.3, 0.3), artifacts_dir=None)
    model.cf.epochs = 1
    model.seq.epochs = 1
    return model


def test_hybrid_respects_top_k_and_excludes_seen():
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid()
    model.fit(dataset)
    seen = dataset.user_items()[1]
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        exclude_item_ids=frozenset(seen),
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend(request)
    assert len(result) <= 3
    assert [item.rank for item in result] == list(range(1, len(result) + 1))
    assert not set(result.item_ids).intersection(seen)
    assert result.model_name == "hybrid_3tier"


def test_hybrid_passes_filtered_candidates_to_tier3():
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid()
    model.fit(dataset)
    user_id = 1
    model.n_train[user_id] = 5  # force full path

    captured = {}

    def fake_scores(user, candidates):
        captured["candidates"] = tuple(candidates)
        return {"cf": np.arange(len(candidates), dtype=float)}

    model._candidate_scores = fake_scores
    constraints = RecommendationConstraints(min_vote_count=1)
    model.set_constraints(constraints)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=user_id,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend(request)
    assert "candidates" in captured
    assert set(result.item_ids).issubset(set(captured["candidates"]))
    assert len(captured["candidates"]) <= model.max_candidates


def test_hybrid_empty_after_constraints():
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid()
    model.fit(dataset)
    model.set_constraints(
        RecommendationConstraints(genres_include=frozenset({"Western"}))
    )
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend(request)
    assert len(result) == 0
    assert result.items == ()


def test_hybrid_cold_user_uses_kb_path():
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid()
    model.fit(dataset)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=999,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend(request)
    assert len(result) <= 3
    assert result.fallback_used is True