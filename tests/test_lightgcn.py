from __future__ import annotations

import math

import numpy as np

from backend.app.recommender.contracts import (
    RecommendationMode,
    RecommendationRequest,
)
from backend.app.recommender.models import LightGCNRecommender
from tests.conftest import make_dataset


def test_lightgcn_obeys_contract_and_cold_start():
    dataset = make_dataset(8, 10, 6)
    model = LightGCNRecommender(dim=8, layers=2, epochs=1)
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
    assert all(math.isfinite(item.score) for item in result)
    assert not set(result.item_ids).intersection(seen)

    cold = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=999,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    cold_result = model.recommend(cold)
    assert cold_result.fallback_used is True


def test_lightgcn_is_deterministic():
    dataset = make_dataset(8, 10, 6)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    first = LightGCNRecommender(dim=8, layers=2, epochs=1, seed=7)
    second = LightGCNRecommender(dim=8, layers=2, epochs=1, seed=7)
    first.fit(dataset)
    second.fit(dataset)
    assert first.recommend(request).item_ids == second.recommend(request).item_ids
    assert np.allclose(first.user_emb, second.user_emb)

def test_lightgcn_artifact_roundtrip_and_load_only(tmp_path):
    dataset = make_dataset(8, 10, 6)
    path = tmp_path / "lightgcn.pt"
    first = LightGCNRecommender(dim=8, layers=2, epochs=1, artifact_path=path)
    first.fit(dataset)
    assert path.exists()
    second = LightGCNRecommender(dim=8, layers=2, epochs=1, artifact_path=path)
    second.fit(dataset, load_only=True)
    assert np.allclose(first.user_emb, second.user_emb)


def test_lightgcn_load_only_rejects_mismatched_ids(tmp_path):
    import pytest
    from backend.app.recommender.contracts import Dataset, IdMap

    dataset = make_dataset(8, 10, 6)
    path = tmp_path / "lightgcn.pt"
    LightGCNRecommender(dim=8, layers=2, epochs=1, artifact_path=path).fit(dataset)
    reordered = Dataset(
        "reordered",
        dataset.ratings,
        IdMap.from_ids([8, 7, 6, 5, 4, 3, 2, 1], dataset.id_map.item_ids),
        dataset.item_features,
        dataset.metadata,
    )
    with pytest.raises(ValueError):
        LightGCNRecommender(dim=8, layers=2, epochs=1, artifact_path=path).fit(
            reordered, load_only=True
        )
