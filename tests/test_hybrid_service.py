from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backend.app.recommender import experiment
from backend.app.recommender.contracts import RecommendationConstraints
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.hybrid_service import HybridService, is_hybrid_enabled
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from backend.app.recommender.models.artifacts import train_split_hash, write_config
from evaluation.splits import build_split
from tests.conftest import make_dataset


def write_processed(tmp_path):
    dataset = make_dataset(8, 10, 10)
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
        }
    )
    movies.to_csv(tmp_path / "movies.csv", index=False)
    users = pd.DataFrame(
        {
            "user_id": list(dataset.id_map.idx_to_user),
            "gender": ["F"] * dataset.id_map.n_users,
            "age": [25] * dataset.id_map.n_users,
            "occupation": [1] * dataset.id_map.n_users,
            "zip": ["10000"] * dataset.id_map.n_users,
        }
    )
    users.to_csv(tmp_path / "users.csv", index=False)
    matrix = np.zeros((len(item_ids), 19), dtype=np.float32)
    for index, item_id in enumerate(item_ids):
        matrix[index, item_id % 19] = 1.0
    np.savez_compressed(
        tmp_path / "item_features.npz",
        matrix=matrix,
        feature_names=np.asarray([f"g{i}" for i in range(19)]),
        item_ids=np.asarray(item_ids, dtype=np.int64),
    )
    (tmp_path / "feature_names.json").write_text(
        json.dumps([f"g{i}" for i in range(19)]), encoding="utf-8"
    )
    return dataset


def write_artifacts(tmp_path):
    processed = tmp_path
    dataset = MovieLens1MLoader(tmp_path / "missing", processed_dir=processed).load()
    split = build_split(dataset, **experiment.split_kwargs())
    artifacts = tmp_path / "artifacts"
    model = HybridRecommender(artifacts_dir=artifacts, seed=42, max_candidates=2000)
    model.cf.epochs = 1
    model.seq.epochs = 1
    model.fit(split.train, split.validation)
    write_config(
        artifacts / "config.json",
        dataset,
        split_dataset=split.train,
        hyperparameters={"test": True},
        seed=42,
        run_id="test-run",
    )
    (artifacts / "beta.json").write_text(
        json.dumps(
            {
                "beta_cf": 0.4,
                "beta_seq": 0.3,
                "beta_cb": 0.3,
                "run_id": "test-run",
                "train_split_hash": train_split_hash(split.train),
            }
        ),
        encoding="utf-8",
    )
    return dataset, split


def _service(tmp_path):
    return HybridService(
        data_dir=tmp_path / "missing",
        processed_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
    )


def test_hybrid_service_recommend_shape(tmp_path):
    write_processed(tmp_path)
    write_artifacts(tmp_path)
    items = _service(tmp_path).recommend(user_id=1, top_k=5)
    assert 0 < len(items) <= 5
    for item in items:
        assert {"id", "item_id", "title", "score", "predicted_score", "reason"} <= set(item)
        assert isinstance(item["score"], float)


def test_hybrid_service_respects_constraints(tmp_path):
    write_processed(tmp_path)
    write_artifacts(tmp_path)
    items = _service(tmp_path).recommend(
        user_id=1, top_k=5, constraints=RecommendationConstraints(year_min=1995)
    )
    assert items
    assert all(item["release_year"] >= 1995 for item in items)


def test_hybrid_service_requires_artifacts(tmp_path):
    write_processed(tmp_path)
    with pytest.raises(RuntimeError, match="artifacts are missing"):
        _service(tmp_path).recommend(user_id=1, top_k=5)


def test_is_hybrid_enabled_default(monkeypatch):
    monkeypatch.delenv("RECSYS_ENGINE", raising=False)
    assert is_hybrid_enabled() is False
    monkeypatch.setenv("RECSYS_ENGINE", "hybrid_3tier")
    assert is_hybrid_enabled() is True
