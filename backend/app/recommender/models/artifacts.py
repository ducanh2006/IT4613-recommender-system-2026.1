"""Artifact sidecars, dataset fingerprints and run configuration.

The offline stack writes ``<model>.pt`` plus a public JSON sidecar containing
the id-map fingerprint and the training-split fingerprint. Loading validates
both fingerprints, so an artifact trained on a different split (or with a
different id order) fails fast instead of silently mixing embeddings.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from ..contracts import Dataset
from ..hashing import hash_id_list, hash_processed_dataset, hash_ratings

SIDECAR_VERSION = 1


class ArtifactMismatchError(ValueError):
    """Raised when an artifact does not belong to the current dataset/split."""


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[3],
        )
        return result.stdout.strip()
    except Exception:
        return None


def _package_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "sklearn", "torch"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "missing"
    return versions


def idmap_hash(dataset: Dataset) -> str:
    """Hash user/item ids in the exact index order used by embeddings."""

    return hash_id_list(
        [("user", item) for item in dataset.id_map.idx_to_user]
        + [("item", item) for item in dataset.id_map.idx_to_item]
    )


def item_idmap_hash(dataset: Dataset) -> str:
    return hash_id_list(list(dataset.id_map.idx_to_item))


def train_split_hash(dataset: Dataset) -> str:
    return hash_ratings(dataset.ratings)


def processed_data_hash(dataset: Dataset) -> str | None:
    value = dataset.metadata.get("processed_data_hash")
    return str(value) if value else None


def sidecar_path(artifact_path: Path) -> Path:
    stem = artifact_path.stem
    return artifact_path.with_name(f"{stem}_idmap.json")


def write_sidecar(
    artifact_path: Path,
    dataset: Dataset,
    *,
    model: str,
    idmap_hash_value: str,
) -> Path:
    path = sidecar_path(artifact_path)
    payload = {
        "version": SIDECAR_VERSION,
        "model": model,
        "processed_data_hash": processed_data_hash(dataset),
        "train_split_hash": train_split_hash(dataset),
        "idmap_hash": idmap_hash_value,
        "user_ids": list(dataset.id_map.idx_to_user),
        "item_ids": list(dataset.id_map.idx_to_item),
        "n_users": dataset.id_map.n_users,
        "n_items": dataset.id_map.n_items,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_sidecar(artifact_path: Path) -> dict[str, Any]:
    path = sidecar_path(artifact_path)
    if not path.exists():
        raise ArtifactMismatchError(f"missing artifact sidecar: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_sidecar(
    artifact_path: Path,
    dataset: Dataset,
    *,
    idmap_hash_value: str,
    require_processed: bool = False,
) -> dict[str, Any]:
    payload = read_sidecar(artifact_path)
    if payload.get("train_split_hash") != train_split_hash(dataset):
        raise ArtifactMismatchError(
            f"{artifact_path} was trained on a different split; delete it or retrain with force_retrain=True"
        )
    if payload.get("idmap_hash") != idmap_hash_value:
        raise ArtifactMismatchError(
            f"{artifact_path} id map does not match the current dataset"
        )
    stored_processed = payload.get("processed_data_hash")
    current_processed = processed_data_hash(dataset)
    if require_processed:
        if not stored_processed or not current_processed:
            raise ArtifactMismatchError(
                f"{artifact_path} sidecar/data is missing processed_data_hash"
            )
        if stored_processed != current_processed:
            raise ArtifactMismatchError(
                f"{artifact_path} was built from different processed data"
            )
    return payload


def write_config(
    path: Path,
    dataset: Dataset,
    *,
    split_dataset: Dataset,
    hyperparameters: Mapping[str, Any],
    seed: int,
    run_id: str | None = None,
    scopes_hash: str | None = None,
    evaluated: bool = False,
) -> dict[str, Any]:
    payload = {
        "processed_data_hash": processed_data_hash(dataset),
        "train_split_hash": train_split_hash(split_dataset),
        "idmap_hashes": {
            "lightgcn": idmap_hash(dataset),
            "sasrec": item_idmap_hash(dataset),
        },
        "scopes_hash": scopes_hash,
        "run_id": run_id,
        "git_commit": _git_commit(),
        "package_versions": _package_versions(),
        "seed": int(seed),
        "split": {
            "protocol": "leave_one_out",
            "min_user_ratings": 5,
            "min_item_ratings": 5,
            "seed": int(seed),
            "cold_user_ratio": 0.0,
        },
        "hyperparameters": dict(hyperparameters),
        "evaluated": bool(evaluated),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def read_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
