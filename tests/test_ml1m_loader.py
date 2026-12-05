from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backend.app.recommender.loaders.ml1m import MovieLens1MLoader


def write_raw(tmp_path):
    (tmp_path / "ratings.dat").write_text(
        "1::10::5::100\n1::11::4::101\n2::10::3::102\n2::11::5::103\n",
        encoding="latin-1",
    )
    (tmp_path / "movies.dat").write_text(
        "10::Ten (1995)::Action|Drama\n11::Eleven (2000)::Comedy\n",
        encoding="latin-1",
    )
    (tmp_path / "users.dat").write_text(
        "1::F::1::0::10000\n2::M::25::2::20000\n", encoding="latin-1"
    )
    return tmp_path


def test_ml1m_loader_raw(tmp_path):
    data_dir = write_raw(tmp_path)
    dataset = MovieLens1MLoader(data_dir).load()
    assert dataset.name == "ml-1m"
    assert dataset.n_ratings == 4
    assert dataset.n_users == 2
    assert dataset.n_items == 2
    assert dataset.metadata["release_years"][10] == 1995
    assert np.isnan(dataset.metadata["item_maturity"][10])
    assert dataset.metadata["user_demographics"][1]["gender"] == "F"
    assert "processed_data_hash" in dataset.metadata
    assert dataset.metadata["release_years"][11] == 2000
    assert dataset.metadata["item_genres"][10] == frozenset({"Action", "Drama"})
    assert dataset.item_features is not None
    assert dataset.item_features.n_features == 19


def test_ml1m_loader_processed(tmp_path):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    processed = tmp_path / "processed"
    processed.mkdir()
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "item_id": [10, 11, 10, 11],
            "rating": [5.0, 4.0, 3.0, 5.0],
            "timestamp": [100, 101, 102, 103],
        }
    )
    ratings.to_csv(processed / "ratings.csv", index=False)
    movies = pd.DataFrame(
        {
            "item_id": [10, 11],
            "title": ["Ten (1995)", "Eleven (2000)"],
            "year": [1995, 2000],
            "genres": ["Action|Drama", "Comedy"],
            "maturity": [0.1, 0.2],
            "avg_rating": [4.0, 4.5],
            "vote_count": [2, 2],
        }
    )
    movies.to_csv(processed / "movies.csv", index=False)
    users = pd.DataFrame(
        {
            "user_id": [1, 2],
            "gender": ["F", "M"],
            "age": [25, 30],
            "occupation": [1, 2],
            "zip": ["10000", "20000"],
        }
    )
    users.to_csv(processed / "users.csv", index=False)
    matrix = np.eye(2, 19, dtype=np.float32)
    np.savez_compressed(
        processed / "item_features.npz",
        matrix=matrix,
        feature_names=np.asarray([f"g{i}" for i in range(19)]),
        item_ids=np.asarray([10, 11], dtype=np.int64),
    )
    (processed / "feature_names.json").write_text(
        json.dumps([f"g{i}" for i in range(19)]), encoding="utf-8"
    )

    dataset = MovieLens1MLoader(data_dir, processed_dir=processed).load()
    assert dataset.n_ratings == 4
    assert dataset.item_features is not None
    assert dataset.item_features.n_features == 19
    assert dataset.metadata["release_years"][10] == 1995
    assert dataset.metadata["item_maturity"][10] == 0.1
    assert dataset.metadata["user_demographics"][1]["gender"] == "F"
    assert "processed_data_hash" in dataset.metadata