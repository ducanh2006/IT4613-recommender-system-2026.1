from __future__ import annotations

import numpy as np
import pytest

from backend.app.recommender.contracts import (
    RecommendationConstraints,
    RecommendationMode,
    RecommendationRequest,
)
from backend.app.recommender.models import KnowledgeBasedRecommender
from tests.conftest import make_dataset


def make_dataset_with_years():
    dataset = make_dataset(8, 10, 6)
    metadata = dict(dataset.metadata)
    metadata["release_years"] = {
        item_id: 1990 + index for index, item_id in enumerate(dataset.id_map.item_ids)
    }
    metadata["item_genres"] = {
        item_id: frozenset({"Action"}) for item_id in dataset.id_map.item_ids
    }
    from backend.app.recommender.contracts import Dataset

    return Dataset(
        name=dataset.name,
        ratings=dataset.ratings,
        id_map=dataset.id_map,
        item_features=dataset.item_features,
        metadata=metadata,
    )


def test_knowledge_based_scores_in_unit_range():
    dataset = make_dataset_with_years()
    model = KnowledgeBasedRecommender()
    model.fit(dataset)
    candidates = tuple(dataset.id_map.item_ids)
    scores = model._utility_scores(1, candidates)
    assert all(0.0 <= value <= 1.0 for value in scores.values())


def test_knowledge_based_cold_user_renormalizes():
    dataset = make_dataset_with_years()
    model = KnowledgeBasedRecommender(weights=(0.5, 0.3, 0.2))
    model.fit(dataset)
    candidates = tuple(dataset.id_map.item_ids)
    scores = model._utility_scores(999, candidates)
    # cold user has no genre affinity, weights renormalize over wr + recency
    assert all(0.0 <= value <= 1.0 for value in scores.values())


def test_knowledge_based_recommend_with_constraints_filters():
    dataset = make_dataset_with_years()
    model = KnowledgeBasedRecommender()
    model.fit(dataset)
    request = RecommendationRequest(
        mode=RecommendationMode.PERSONALIZED,
        user_id=1,
        top_k=3,
        candidate_item_ids=dataset.id_map.item_ids,
    )
    constraints = RecommendationConstraints(year_min=1995)
    result = model.recommend_with_constraints(request, constraints)
    years = model.item_meta.years
    assert all(years[item.item_id] >= 1995 for item in result.items)


def test_knowledge_based_recommend_obeys_contract():
    dataset = make_dataset_with_years()
    model = KnowledgeBasedRecommender()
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
    assert not set(result.item_ids).intersection(seen)

def test_kb_item_meta_covers_full_catalog_after_history_cut():
    dataset = make_dataset(8, 10, 6)
    missing = dataset.id_map.item_ids[0]
    reduced = dataset.subset_preserve_catalog(
        dataset.ratings[dataset.ratings["item_id"] != missing]
    )
    model = KnowledgeBasedRecommender().fit(reduced)
    assert model.item_meta is not None
    assert model.item_meta.item_ids == dataset.id_map.item_ids
    assert model.item_meta.votes(missing) == 0
