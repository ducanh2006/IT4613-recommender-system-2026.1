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


def test_combine_empty_returns_none():
    assert combine({}, {"cf": 1.0}) is None


def build_hybrid(tmp_path):
    model = HybridRecommender(beta=(0.4, 0.3, 0.3), artifacts_dir=tmp_path / "artifacts")
    model.cf.epochs = 1
    model.seq.epochs = 1
    return model


def test_hybrid_respects_top_k_and_excludes_seen(tmp_path):
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid(tmp_path)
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


def test_hybrid_passes_filtered_candidates_to_tier3(tmp_path):
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid(tmp_path)
    model.fit(dataset)
    user_id = 1
    model.n_train[user_id] = 5  # force full path

    captured = {}

    def fake_scores(user, candidates):
        captured["candidates"] = tuple(candidates)
        return {"cf": np.arange(len(candidates), dtype=float)}

    model.module_scores = fake_scores
    constraints = RecommendationConstraints(min_vote_count=1)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=user_id,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend_with_constraints(request, constraints)
    assert "candidates" in captured
    assert set(result.item_ids).issubset(set(captured["candidates"]))
    assert len(captured["candidates"]) <= model.max_candidates


def test_hybrid_empty_after_constraints(tmp_path):
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid(tmp_path)
    model.fit(dataset)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    result = model.recommend_with_constraints(
        request,
        RecommendationConstraints(genres_include=frozenset({"Western"})),
    )
    assert len(result) == 0
    assert result.items == ()


def test_hybrid_cold_user_uses_kb_path(tmp_path):
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid(tmp_path)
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

def test_default_request_excludes_seen(tmp_path):
    dataset = make_dataset(8, 10, 6)
    model = build_hybrid(tmp_path)
    model.fit(dataset)
    seen = dataset.user_items()[1]
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=5,
    )
    result = model.recommend(request)
    assert not set(result.item_ids).intersection(seen)


def test_max_candidates_none_keeps_pool():
    from backend.app.recommender.hybrid.cascade import cascade_candidates
    from backend.app.recommender.contracts import ItemMetadataTable

    meta = ItemMetadataTable(item_ids=(1, 2, 3, 4))
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED, user_id=1, top_k=2
    )
    candidates, counts = cascade_candidates(
        request,
        constraints=None,
        item_meta=meta,
        max_candidates=None,
    )
    assert candidates == (1, 2, 3, 4)
    assert "capped" not in counts


def test_base_score_candidates_requires_override():
    from backend.app.recommender.models._base import BaseRecommender

    with pytest.raises(NotImplementedError):
        BaseRecommender().score_candidates(1, (2, 3))


def test_kb_score_candidates_is_pure():
    from backend.app.recommender.models import KnowledgeBasedRecommender

    dataset = make_dataset(8, 10, 6)
    model = KnowledgeBasedRecommender().fit(dataset)
    seen_item = next(iter(dataset.user_items()[1]))
    scores = model.score_candidates(1, (seen_item,))
    assert seen_item in scores


def _string_dataset():
    from backend.app.recommender.contracts import Dataset, IdMap, ItemFeatures

    users = ("u1", "u2", "u3", "u4")
    items = ("i1", "i2", "i3", "i4", "i5")
    rows = []
    for u in users:
        for item in items:
            rows.append(
                {
                    "user_id": u,
                    "item_id": item,
                    "rating": 5.0,
                    "timestamp": len(rows),
                }
            )
    import pandas as pd

    frame = pd.DataFrame(rows)
    features = ItemFeatures(
        item_ids=items,
        feature_names=("f0", "f1"),
        matrix=np.eye(5, 2, dtype=np.float32),
    )
    return Dataset(
        "strings",
        frame,
        IdMap.from_ids(users, items),
        features,
        {"rating_min": 1.0, "rating_max": 5.0},
    )


def test_hybrid_module_scores_supports_string_ids(tmp_path):
    dataset = _string_dataset()
    model = build_hybrid(tmp_path)
    model.fit(dataset)
    scores = model.module_scores("u1", tuple(dataset.id_map.item_ids))
    assert "cf" in scores
    assert np.isfinite(scores["cf"]).any()
