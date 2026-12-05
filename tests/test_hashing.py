from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.app.recommender.contracts import Dataset, IdMap, ItemFeatures
from backend.app.recommender.hashing import (
    canonical_json,
    hash_features,
    hash_id_list,
    hash_processed_dataset,
    hash_ratings,
)


def _features(matrix):
    return ItemFeatures(
        item_ids=(1, 2),
        feature_names=("a", "b"),
        matrix=np.asarray(matrix, dtype=np.float32),
    )


def test_canonical_json_handles_nan_and_numpy():
    payload = canonical_json({"b": np.float64("nan"), "a": np.int64(3), "c": [1.5, None]})
    assert '"b":null' in payload
    assert '"a":3' in payload


def test_hash_id_list_is_order_sensitive():
    assert hash_id_list([1, 2, 3]) != hash_id_list([3, 2, 1])


def test_hash_features_dense_is_stable_and_rounded():
    first = hash_features(_features([[0.12345678, 0.0], [0.0, 1.0]]))
    second = hash_features(_features([[0.12345679, 0.0], [0.0, 1.0]]))
    assert first == second
    assert first != hash_features(_features([[0.2, 0.0], [0.0, 1.0]]))


def test_hash_features_sparse_is_stable():
    from types import SimpleNamespace

    from scipy.sparse import csr_matrix

    def sparse_view():
        return SimpleNamespace(
            item_ids=(1, 2),
            feature_names=("a", "b"),
            matrix=csr_matrix(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
        )

    assert hash_features(sparse_view()) == hash_features(sparse_view())
    assert hash_features(sparse_view()) != hash_features(_features([[1.0, 0.0], [0.0, 1.0]]))


def test_hash_ratings_is_order_independent():
    frame = pd.DataFrame(
        {
            "user_id": [1, 2],
            "item_id": [10, 20],
            "rating": [5.0, 3.0],
            "timestamp": [1, 2],
        }
    )
    assert hash_ratings(frame) == hash_ratings(frame.iloc[::-1])


def test_processed_dataset_hash_covers_movies_and_features():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1],
            "item_id": [10, 11],
            "rating": [5.0, 4.0],
            "timestamp": [1, 2],
        }
    )
    id_map = IdMap.from_ids([1], [10, 11])
    features = ItemFeatures(
        item_ids=(10, 11),
        feature_names=("a", "b"),
        matrix=np.eye(2, dtype=np.float32),
    )
    metadata = {
        "item_titles": {10: "A (1990)", 11: "B (2000)"},
        "release_years": {10: 1990, 11: 2000},
        "item_genres": {10: frozenset({"Action"}), 11: frozenset({"Comedy"})},
        "item_maturity": {10: 0.1, 11: float("nan")},
        "user_demographics": {1: {"gender": "F", "age": 25, "occupation": 1, "zip": "1"}},
    }
    first = Dataset("tiny", ratings, id_map, features, metadata)
    second = Dataset(
        "tiny",
        ratings,
        id_map,
        ItemFeatures((10, 11), ("a", "b"), np.eye(2, dtype=np.float32) * 2),
        metadata,
    )
    assert hash_processed_dataset(first) != hash_processed_dataset(second)
    assert hash_processed_dataset(first) == hash_processed_dataset(
        Dataset("tiny", ratings, id_map, features, metadata)
    )


def test_processed_hash_changes_with_movie_metadata():
    ratings = pd.DataFrame(
        {"user_id": [1], "item_id": [10], "rating": [5.0], "timestamp": [1]}
    )
    id_map = IdMap.from_ids([1], [10])
    features = ItemFeatures((10,), ("a",), np.ones((1, 1), dtype=np.float32))
    metadata = {"item_titles": {10: "A"}}
    first = Dataset("tiny", ratings, id_map, features, metadata)
    metadata2 = {"item_titles": {10: "B"}}
    second = Dataset("tiny", ratings, id_map, features, metadata2)
    assert hash_processed_dataset(first) != hash_processed_dataset(second)
