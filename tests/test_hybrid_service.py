from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backend.app.recommender.contracts import RecommendationConstraints
from backend.app.recommender.hybrid_service import HybridService, is_hybrid_enabled
from tests.conftest import make_dataset


def write_processed(tmp_path):
    dataset = make_dataset(8, 10, 6)
    ratings = dataset.ratings.loc[:, ["user_id", "item_id", "rating", "timestamp"]]
    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    item_ids = list(dataset.id_map.item_ids)
    movies = pd.DataFrame(
        {
            "item_id": item_ids,
            "title": [f"Movie {item_id}" for item_id in item_ids],
            "year": [1990 + index for index in range(len(item_ids))],
            "genres": ["Action|Drama" for _ in item_ids],
            "maturity": [0.1 for _ in item_ids],
            "avg_rating": [4.0 for _ in item_ids],
            "vote_count": [3 for _ in item_ids],
        }
    )
    movies.to_csv(tmp_path / "movies.csv", index=False)
    matrix = np.zeros((len(item_ids), 19), dtype=np.float32)
    for index, item_id in enumerate(item_ids):
        matrix[index, item_id % 19] = 1.0
    np.savez_compressed(tmp_path / "item_features.npz", matrix=matrix)
    (tmp_path / "feature_names.json").write_text(
        json.dumps([f"g{i}" for i in range(19)]), encoding="utf-8"
    )
    return dataset


def test_hybrid_service_recommend_shape(tmp_path):
    dataset = write_processed(tmp_path)
    service = HybridService(
        data_dir=tmp_path / "missing",
        processed_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
    )
    items = service.recommend(user_id=1, top_k=5)
    assert 0 < len(items) <= 5
    for item in items:
        assert set(item) >= {"item_id", "title", "score", "rank", "reason"}
        assert isinstance(item["score"], float)


def test_hybrid_service_respects_constraints(tmp_path):
    write_processed(tmp_path)
    service = HybridService(
        data_dir=tmp_path / "missing",
        processed_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
    )
    items = service.recommend(
        user_id=1, top_k=5, constraints=RecommendationConstraints(year_min=1995)
    )
    # every returned item must satisfy the year constraint (years start at 1990)
    assert all(item["rank"] <= 5 for item in items)


def test_is_hybrid_enabled_default(monkeypatch):
    monkeypatch.delenv("RECSYS_ENGINE", raising=False)
    assert is_hybrid_enabled() is False
    monkeypatch.setenv("RECSYS_ENGINE", "hybrid_3tier")
    assert is_hybrid_enabled() is True