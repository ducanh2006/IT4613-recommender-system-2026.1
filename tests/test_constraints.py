from __future__ import annotations

import pytest

from backend.app.recommender.contracts import (
    ItemMetadataTable,
    RecommendationConstraints,
)
from backend.app.recommender.hybrid.cascade import apply_constraints, cascade_candidates
from backend.app.recommender.contracts import RecommendationMode, RecommendationRequest


def make_meta() -> ItemMetadataTable:
    return ItemMetadataTable(
        item_ids=(1, 2, 3, 4),
        years={1: 1990, 2: 2000, 3: 2010, 4: None},
        genres={
            1: frozenset({"Action"}),
            2: frozenset({"Comedy", "Drama"}),
            3: frozenset({"Action", "Sci-Fi"}),
            4: frozenset({"Horror"}),
        },
        maturity={1: 0.1, 2: 0.5, 3: 0.9, 4: None},
        vote_count={1: 100, 2: 5, 3: 50, 4: 1},
        avg_rating={1: 4.0, 2: 3.0, 3: 4.5, 4: 2.0},
    )


def test_constraints_defaults_are_immutable():
    constraints = RecommendationConstraints(genres_include=["Action"])
    assert isinstance(constraints.genres_include, frozenset)
    with pytest.raises(ValueError):
        RecommendationConstraints(year_min=2000, year_max=1990)
    with pytest.raises(ValueError):
        RecommendationConstraints(max_maturity=1.5)


def test_apply_constraints_no_constraints_keeps_all():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2, 3, 4), constraints=None, item_meta=meta
    )
    assert survivors == (1, 2, 3, 4)
    assert all(value == 0 for value in counts.values())


def test_apply_constraints_seen_and_order_preserved():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (3, 1, 2), constraints=RecommendationConstraints(), item_meta=meta,
        seen_items=frozenset({1}),
    )
    assert survivors == (3, 2)
    assert counts["seen"] == 1


def test_apply_constraints_year_boundary_and_unknown():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2, 3, 4, 99),
        constraints=RecommendationConstraints(year_min=2000, year_max=2000),
        item_meta=meta,
    )
    assert survivors == (2,)
    assert counts["year"] == 3
    assert counts["unknown_item"] == 1


def test_apply_constraints_genre_include_exclude():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2, 3, 4),
        constraints=RecommendationConstraints(genres_include=frozenset({"Action"})),
        item_meta=meta,
    )
    assert survivors == (1, 3)
    assert counts["genre_include"] == 2

    survivors, counts = apply_constraints(
        (1, 2, 3, 4),
        constraints=RecommendationConstraints(genres_exclude=frozenset({"Horror"})),
        item_meta=meta,
    )
    assert survivors == (1, 2, 3)
    assert counts["genre_exclude"] == 1


def test_apply_constraints_maturity_drops_unknown():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2, 3, 4),
        constraints=RecommendationConstraints(max_maturity=0.5),
        item_meta=meta,
    )
    assert survivors == (1, 2)
    assert counts["maturity"] == 2  # item 3 too mature, item 4 unknown


def test_apply_constraints_min_vote_count():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2, 3, 4),
        constraints=RecommendationConstraints(min_vote_count=10),
        item_meta=meta,
    )
    assert survivors == (1, 3)
    assert counts["vote_count"] == 2


def test_apply_constraints_empty_result():
    meta = make_meta()
    survivors, counts = apply_constraints(
        (1, 2),
        constraints=RecommendationConstraints(genres_include=frozenset({"Western"})),
        item_meta=meta,
    )
    assert survivors == ()
    assert counts["genre_include"] == 2


def test_cascade_candidates_caps_with_utility():
    meta = make_meta()
    request = RecommendationRequest(mode=RecommendationMode.PERSONALIZED, user_id=1, top_k=2)
    candidates, counts = cascade_candidates(
        request,
        constraints=None,
        item_meta=meta,
        max_candidates=2,
        utility={1: 0.1, 2: 0.9, 3: 0.5, 4: 0.2},
    )
    assert candidates == (2, 3)
    assert counts.get("capped") == 2