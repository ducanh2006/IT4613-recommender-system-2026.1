"""Deterministic, content-level hashing for processed ML-1M data.

The same functions are used by ``prepare_ml1m.py`` and by the loader so the
manifest fingerprint can be recomputed from the loaded ``Dataset`` instead of
trusting the manifest. Feature matrices are hashed from their logical values
(rounded float32), never from the bytes of an ``.npz`` archive, because zip
timestamps make archive bytes non-reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

try:  # scipy is a project dependency, but keep the fallback cheap
    from scipy.sparse import issparse
except Exception:  # pragma: no cover - only for minimal environments
    def issparse(value: object) -> bool:  # type: ignore[no-redef]
        return False


def _normalize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_normalize(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        _normalize(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_id_list(ids: Iterable[Hashable]) -> str:
    """Hash identifiers in their index order (no sorting)."""

    return _sha256_text(canonical_json(list(ids)))


def hash_ratings(frame: pd.DataFrame) -> str:
    rows = [
        [str(row.user_id), str(row.item_id), float(row.rating), int(row.timestamp)]
        for row in frame.itertuples(index=False)
    ]
    rows.sort()
    return _sha256_text(canonical_json(rows))


def hash_features(features: Any) -> str | None:
    if features is None:
        return None
    matrix = features.matrix
    if issparse(matrix):
        matrix = matrix.tocsr()
        payload = {
            "kind": "sparse",
            "shape": list(matrix.shape),
            "indptr": matrix.indptr.tolist(),
            "indices": matrix.indices.tolist(),
            "data": np.round(matrix.data.astype(np.float32), 6).tolist(),
        }
    else:
        array = np.asarray(matrix, dtype=np.float32)
        payload = {
            "kind": "dense",
            "shape": list(array.shape),
            "data": np.round(array, 6).astype("<f4").tobytes().hex(),
        }
    payload["item_ids"] = list(features.item_ids)
    payload["feature_names"] = list(features.feature_names)
    return _sha256_text(canonical_json(payload))


def hash_processed_dataset(dataset: Any) -> str:
    """Fingerprint the logical processed dataset (ratings + metadata + features)."""

    metadata = dataset.metadata
    item_ids = list(dataset.id_map.item_ids)
    titles = metadata.get("item_titles", {})
    years = metadata.get("release_years", {})
    genres = metadata.get("item_genres", {})
    maturity = metadata.get("item_maturity", {})
    movies = [
        {
            "item_id": item_id,
            "title": titles.get(item_id),
            "year": years.get(item_id),
            "genres": sorted(genres.get(item_id, ())),
            "maturity": maturity.get(item_id),
        }
        for item_id in item_ids
    ]
    users = metadata.get("user_demographics", {})
    payload = {
        "ratings": hash_ratings(dataset.ratings),
        "movies": movies,
        "users": users,
        "features": hash_features(dataset.item_features),
        "n_users": dataset.id_map.n_users,
        "n_items": dataset.id_map.n_items,
    }
    return _sha256_text(canonical_json(payload))


def hash_file(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
