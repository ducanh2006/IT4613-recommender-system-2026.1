from __future__ import annotations

import math

from backend.app.recommender.contracts import (
    RecommendationMode,
    RecommendationRequest,
)
from backend.app.recommender.models import SASRecRecommender
from tests.conftest import make_dataset


def test_sasrec_obeys_contract_and_cold_start():
    dataset = make_dataset(8, 10, 6)
    model = SASRecRecommender(maxlen=5, hidden=8, heads=2, blocks=1, ffn=16, epochs=1)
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


def test_sasrec_is_deterministic():
    dataset = make_dataset(8, 10, 6)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    kwargs = dict(maxlen=5, hidden=8, heads=2, blocks=1, ffn=16, epochs=1, seed=7)
    first = SASRecRecommender(**kwargs)
    second = SASRecRecommender(**kwargs)
    first.fit(dataset)
    second.fit(dataset)
    assert first.recommend(request).item_ids == second.recommend(request).item_ids

def test_sasrec_inference_context_empty_sequence_does_not_fallback():
    dataset = make_dataset(8, 10, 6)
    model = SASRecRecommender(maxlen=5, hidden=8, heads=2, blocks=1, ffn=16, epochs=1)
    model.fit(dataset)
    user = 1
    before = model.score_candidates(user, dataset.id_map.item_ids)
    assert before
    with model.inference_context({user: []}):
        assert model.score_candidates(user, dataset.id_map.item_ids) == {}
    after = model.score_candidates(user, dataset.id_map.item_ids)
    assert after.keys() == before.keys()


def test_sasrec_artifact_roundtrip_and_load_only(tmp_path):
    dataset = make_dataset(8, 10, 6)
    path = tmp_path / "sasrec.pt"
    first = SASRecRecommender(maxlen=5, hidden=8, heads=2, blocks=1, ffn=16, epochs=1, artifact_path=path)
    first.fit(dataset)
    assert path.exists()
    second = SASRecRecommender(maxlen=5, hidden=8, heads=2, blocks=1, ffn=16, epochs=1, artifact_path=path)
    second.fit(dataset, load_only=True)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    assert first.recommend(request).item_ids == second.recommend(request).item_ids
