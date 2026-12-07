from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.recommender.contracts import ItemMetadataTable
from backend.app.recommender.hybrid.rerank_features import (
    FEATURE_GROUPS,
    FEATURE_INDEX,
    FEATURE_NAMES,
    RerankContext,
    build_features,
    drop_groups,
    user_genre_profiles,
)


def _metadata() -> ItemMetadataTable:
    return ItemMetadataTable(
        item_ids=(1, 2, 3),
        years={1: 1990, 2: 2000, 3: 2010},
        genres={
            1: frozenset({"Action"}),
            2: frozenset({"Comedy"}),
            3: frozenset({"Action", "Comedy"}),
        },
        vote_count={1: 10, 2: 20, 3: 30},
        avg_rating={1: 3.5, 2: 4.0, 3: 4.5},
    )


def _context(profile=frozenset({"Action"})) -> RerankContext:
    return RerankContext(
        item_meta=_metadata(),
        popularity={1: 0.5, 2: 0.2},
        genre_profile=profile,
        n_train=10,
    )


def test_feature_names_are_unique_and_grouped():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert tuple(grouped) == FEATURE_NAMES


def test_build_features_shape_and_semantics():
    candidates = (1, 2, 3)
    arrays = {
        "cf": np.array([1.0, 2.0, 3.0]),
        "seq": np.array([3.0, 2.0, 1.0]),
    }
    matrix = build_features(
        candidates,
        arrays,
        {1: 0.9},
        _context(),
        {"cf": 0.5, "seq": 0.5},
    )
    assert matrix.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(matrix[:, FEATURE_INDEX["cf_raw"]]).all()
    # best cf score (item 3) gets rank 1, worst (item 1) rank 0
    assert matrix[2, FEATURE_INDEX["cf_rank"]] == 1.0
    assert matrix[0, FEATURE_INDEX["cf_rank"]] == 0.0
    # has_cb is 0 because no cb array was supplied; cb_raw stays NaN
    assert matrix[0, FEATURE_INDEX["has_cb"]] == 0.0
    assert np.isnan(matrix[0, FEATURE_INDEX["cb_raw"]])
    # genre match against an Action-only profile
    assert matrix[0, FEATURE_INDEX["genre_match"]] == 1.0
    assert matrix[1, FEATURE_INDEX["genre_match"]] == 0.0
    assert matrix[0, FEATURE_INDEX["year"]] == 1990
    assert matrix[0, FEATURE_INDEX["popularity"]] == 0.5
    assert matrix[0, FEATURE_INDEX["is_cold"]] == 0.0


def test_build_features_cold_user_flag():
    context = RerankContext(
        item_meta=_metadata(),
        popularity={},
        genre_profile=frozenset(),
        n_train=0,
        threshold=5,
    )
    matrix = build_features((1,), {}, {}, context, {})
    assert matrix[0, FEATURE_INDEX["is_cold"]] == 1.0
    assert matrix[0, FEATURE_INDEX["genre_match"]] == 0.0


def test_build_features_empty_candidates():
    matrix = build_features((), {}, {}, _context(), {})
    assert matrix.shape == (0, len(FEATURE_NAMES))


def test_drop_groups_blanks_only_that_group():
    matrix = build_features(
        (1, 2, 3),
        {"cf": np.array([1.0, 2.0, 3.0])},
        {},
        _context(),
        {"cf": 1.0},
    )
    dropped = drop_groups(matrix, ("cf",))
    for name in FEATURE_GROUPS["cf"]:
        assert np.isnan(dropped[:, FEATURE_INDEX[name]]).all()
    kept = FEATURE_INDEX["seq_raw"]
    assert np.array_equal(dropped[:, kept], matrix[:, kept], equal_nan=True)


def test_user_genre_profiles_picks_top_genres():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2],
            "item_id": [1, 1, 2, 3],
            "rating": [5.0, 4.0, 2.0, 5.0],
        }
    )
    profiles = user_genre_profiles(ratings, _metadata(), top_k=2)
    # user 1 only has high ratings on Action item 1 (item 2 was rated 2)
    assert profiles[1] == frozenset({"Action"})
    assert profiles[2] == frozenset({"Action", "Comedy"})


def test_user_genre_profiles_empty():
    assert user_genre_profiles(pd.DataFrame(), _metadata()) == {}


def test_missing_reranker_artifact_disables_stage2(tmp_path):
    from backend.app.recommender.hybrid.three_tier import HybridRecommender

    model = HybridRecommender(
        artifacts_dir=tmp_path, reranker_path=tmp_path / "missing.txt"
    )
    assert model._reranker is None


def test_rerank_top_n_must_be_positive(tmp_path):
    import pytest

    from backend.app.recommender.hybrid.three_tier import HybridRecommender

    with pytest.raises(ValueError):
        HybridRecommender(artifacts_dir=tmp_path, rerank_top_n=0)
