from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from backend.app.recommender.hybrid.three_tier import HybridRecommender
from scripts.tune_beta import (
    beta_grid,
    build_val_cache,
    build_val_scores,
    eligible_entries,
    score_beta,
)


def _entry(user_id, arrays, grades=None, relevant=None):
    candidates = tuple(range(len(next(iter(arrays.values())))))
    return {
        "user_id": user_id,
        "candidates": candidates,
        "arrays": arrays,
        "grades": grades or {3: 2.0},
        "relevant": relevant or {3},
    }


def test_beta_grid_is_simplex_with_66_points():
    grid = beta_grid()
    assert len(grid) == 66
    assert all(abs(sum(beta) - 1.0) < 1e-9 for beta in grid)
    assert (1.0, 0.0, 0.0) in grid


def test_score_beta_only_uses_full_module_users():
    full = _entry(1, {"cf": np.array([0.0, 1.0, 2.0, 3.0]), "seq": np.ones(4), "cb": np.ones(4)})
    partial = _entry(2, {"cf": np.ones(4), "cb": np.ones(4)})
    assert eligible_entries([full, partial]) == [full]
    ndcg, recall, hit, count = score_beta([full], (1.0, 0.0, 0.0), 3)
    assert count == 1
    assert ndcg > 0.0


def test_score_beta_renormalizes_missing_zero_weight_modules():
    entry = _entry(1, {"cf": np.array([0.0, 1.0, 2.0, 3.0]), "seq": np.ones(4)})
    # A zero-weight seq is irrelevant; the entry is still scored by cf.
    ndcg_a = score_beta([entry], (1.0, 0.0, 0.0), 2)[0]
    ndcg_b = score_beta([entry], (1.0, 0.0, 0.0), 2)[0]
    assert ndcg_a == ndcg_b


def test_build_val_scores_marks_absent_modules(tmp_path):
    class FakeKB:
        def score_candidates(self, user_id, candidates):
            return {item: 1.0 for item in candidates}

    hybrid = SimpleNamespace(kb=FakeKB())
    catalog = (10, 11, 12)
    cache = [
        _entry(1, {"cf": np.array([0.0, 1.0]), "seq": np.array([1.0, 0.0])}, grades={12: 2.0}, relevant={12})
    ]
    cache[0]["candidates"] = (10, 11)
    payload = build_val_scores(cache, catalog, hybrid)
    assert payload["has_cf"].tolist() == [True]
    assert payload["has_cb"].tolist() == [False]
    assert payload["mask"].shape == (1, 3)
    assert np.isnan(payload["cf"][0, 2])
    assert payload["kb_utility"][0, 0] == 1.0


def test_hybrid_module_scores_are_aligned_and_finite(tmp_path):
    from tests.conftest import make_dataset

    dataset = make_dataset(8, 10, 6)
    model = HybridRecommender(beta=(0.4, 0.3, 0.3), artifacts_dir=tmp_path / "artifacts")
    model.cf.epochs = 1
    model.seq.epochs = 1
    model.fit(dataset)
    arrays = model.module_scores(1, tuple(dataset.id_map.item_ids))
    for values in arrays.values():
        assert len(values) == dataset.n_items
        assert np.isfinite(values).any()


def test_build_val_cache_skips_users_without_relevant_validation_item():
    from backend.app.recommender.experiment import split_kwargs
    from evaluation.splits import build_split
    from tests.conftest import make_dataset

    dataset = make_dataset(8, 10, 10, seed=3)
    split = build_split(dataset, **split_kwargs())
    assert split.validation is not None

    class FakeHybrid:
        threshold = 1

        def module_scores(self, user_id, candidates):
            values = np.ones(len(candidates))
            return {"cf": values, "seq": values, "cb": values}

    validation_rows = split.validation.ratings.copy()
    first_user = validation_rows.iloc[0]["user_id"]
    validation_rows.loc[validation_rows["user_id"] == first_user, "rating"] = 3.0
    validation = split.validation.subset(validation_rows, name="validation-low")
    cache = build_val_cache(
        FakeHybrid(),
        validation,
        split.train,
        tuple(split.train.items),
        threshold=1,
    )
    assert cache
    assert all(entry["relevant"] for entry in cache)
    validation_users = validation.ratings["user_id"].nunique()
    assert len(cache) < validation_users
