from __future__ import annotations

import json

import numpy as np
import pytest

from backend.app.recommender.contracts import Dataset, IdMap, ItemFeatures
from backend.app.recommender.models.artifacts import (
    ArtifactMismatchError,
    idmap_hash,
    read_config,
    read_sidecar,
    validate_sidecar,
    write_config,
    write_sidecar,
)


def _dataset(user_ids=(1, 2), item_ids=(10, 11)) -> Dataset:
    ratings = []
    for offset, user_id in enumerate(user_ids):
        for item_id in item_ids:
            ratings.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "rating": 5.0,
                    "timestamp": offset + item_id,
                }
            )
    import pandas as pd

    frame = pd.DataFrame(ratings).sort_values(
        ["timestamp", "user_id", "item_id"], kind="mergesort"
    ).reset_index(drop=True)
    features = ItemFeatures(
        item_ids=tuple(item_ids),
        feature_names=("a",),
        matrix=np.ones((len(item_ids), 1), dtype=np.float32),
    )
    return Dataset(
        "tiny",
        frame,
        IdMap.from_ids(list(user_ids), list(item_ids)),
        features,
        {"processed_data_hash": "processed-1"},
    )


def test_sidecar_roundtrip(tmp_path):
    dataset = _dataset()
    artifact = tmp_path / "lightgcn.pt"
    write_sidecar(artifact, dataset, model="lightgcn", idmap_hash_value=idmap_hash(dataset))
    payload = read_sidecar(artifact)
    assert payload["train_split_hash"]
    validate_sidecar(artifact, dataset, idmap_hash_value=idmap_hash(dataset))


def test_sidecar_rejects_reordered_ids(tmp_path):
    dataset = _dataset()
    artifact = tmp_path / "lightgcn.pt"
    write_sidecar(artifact, dataset, model="lightgcn", idmap_hash_value=idmap_hash(dataset))
    reordered = Dataset(
        "tiny",
        dataset.ratings,
        IdMap.from_ids([2, 1], [10, 11]),
        dataset.item_features,
        {"processed_data_hash": "processed-1"},
    )
    with pytest.raises(ArtifactMismatchError, match="id map"):
        validate_sidecar(artifact, reordered, idmap_hash_value=idmap_hash(reordered))


def test_sidecar_requires_processed_hash_when_requested(tmp_path):
    dataset = _dataset()
    artifact = tmp_path / "lightgcn.pt"
    write_sidecar(artifact, dataset, model="lightgcn", idmap_hash_value=idmap_hash(dataset))
    plain = Dataset(
        "tiny",
        dataset.ratings,
        dataset.id_map,
        dataset.item_features,
        {},
    )
    with pytest.raises(ArtifactMismatchError, match="processed_data_hash"):
        validate_sidecar(
            artifact,
            plain,
            idmap_hash_value=idmap_hash(plain),
            require_processed=True,
        )


def test_write_config_has_trace_fields(tmp_path):
    dataset = _dataset()
    path = tmp_path / "config.json"
    payload = write_config(
        path,
        dataset,
        split_dataset=dataset,
        hyperparameters={"dim": 8},
        seed=42,
        run_id="run-1",
    )
    assert payload["processed_data_hash"] == "processed-1"
    assert payload["run_id"] == "run-1"
    assert read_config(path)["hyperparameters"]["dim"] == 8
    assert json.loads(path.read_text())["git_commit"] is not None
