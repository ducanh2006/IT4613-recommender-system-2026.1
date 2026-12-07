"""Shared feature construction for the stage-2 reranker.

Both the offline dataset builder (``scripts/build_rerank_dataset.py``) and the
serving path (``HybridRecommender``) call :func:`build_features`, so training and
inference see exactly the same columns in the same order.

Feature groups are declared in :data:`FEATURE_GROUPS` so the evaluation script
can ablate a whole group (e.g. everything coming from ``cf``) without retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping

import numpy as np
import pandas as pd

from ..contracts import ItemMetadataTable
from ..models._base import min_max_normalize
from .weighted import combine

MODULE_KEYS = ("cf", "seq", "cb")

# Ordered: this is the authoritative column order of the feature matrix.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "blend": ("blend",),
    "cf": ("cf_raw", "cf_norm", "cf_rank"),
    "seq": ("seq_raw", "seq_norm", "seq_rank"),
    "cb": ("cb_raw", "cb_norm", "cb_rank"),
    "kb": ("kb_raw", "kb_norm", "kb_rank"),
    "flags": ("has_cf", "has_seq", "has_cb"),
    "metadata": (
        "genre_match",
        "year",
        "popularity",
        "avg_rating",
        "vote_count",
    ),
    "user": ("n_train", "is_cold"),
}

FEATURE_NAMES: tuple[str, ...] = tuple(
    name for names in FEATURE_GROUPS.values() for name in names
)
FEATURE_INDEX: dict[str, int] = {name: index for index, name in enumerate(FEATURE_NAMES)}


@dataclass(frozen=True)
class RerankContext:
    """Per-user, per-request information that does not depend on a candidate."""

    item_meta: ItemMetadataTable
    popularity: Mapping[Hashable, float]
    genre_profile: frozenset[str]
    n_train: int
    threshold: int = 5


def _rank_feature(values: np.ndarray) -> np.ndarray:
    """Percentile rank in ``[0, 1]`` (best = 1); non-finite values get 0."""

    values = np.asarray(values, dtype=float)
    result = np.zeros(len(values), dtype=float)
    finite = np.isfinite(values)
    count = int(finite.sum())
    if count <= 1:
        return result
    positions = np.empty(count, dtype=float)
    order = np.argsort(-values[finite], kind="mergesort")
    positions[order] = np.arange(count, dtype=float) / (count - 1)
    result[finite] = 1.0 - positions
    return result


def _score_block(values: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values is None:
        size = 0
        return (
            np.full(size, np.nan),
            np.zeros(size),
            np.zeros(size),
        )
    array = np.asarray(values, dtype=float)
    return array, min_max_normalize(array), _rank_feature(array)


def build_features(
    candidates: tuple[Hashable, ...],
    module_arrays: Mapping[str, np.ndarray],
    kb_scores: Mapping[Hashable, float],
    context: RerankContext,
    beta: Mapping[str, float],
) -> np.ndarray:
    """Return a ``(len(candidates), len(FEATURE_NAMES))`` float32 matrix."""

    n = len(candidates)
    matrix = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    if n == 0:
        return matrix

    combined = combine(module_arrays, beta)
    matrix[:, FEATURE_INDEX["blend"]] = (
        np.asarray(combined, dtype=float) if combined is not None else 0.0
    )

    for key in MODULE_KEYS:
        raw, norm, rank = _score_block(module_arrays.get(key))
        if len(raw) != n:
            raw = np.full(n, np.nan)
            norm = np.zeros(n)
            rank = np.zeros(n)
        matrix[:, FEATURE_INDEX[f"{key}_raw"]] = raw
        matrix[:, FEATURE_INDEX[f"{key}_norm"]] = norm
        matrix[:, FEATURE_INDEX[f"{key}_rank"]] = rank
        matrix[:, FEATURE_INDEX[f"has_{key}"]] = float(np.isfinite(raw).any())

    kb_raw = np.array([float(kb_scores.get(item, np.nan)) for item in candidates])
    matrix[:, FEATURE_INDEX["kb_raw"]] = kb_raw
    matrix[:, FEATURE_INDEX["kb_norm"]] = min_max_normalize(kb_raw)
    matrix[:, FEATURE_INDEX["kb_rank"]] = _rank_feature(kb_raw)

    profile = context.genre_profile
    profile_size = max(len(profile), 1)
    for row, item_id in enumerate(candidates):
        genres = context.item_meta.genres_of(item_id)
        matrix[row, FEATURE_INDEX["genre_match"]] = (
            len(genres & profile) / profile_size if profile else 0.0
        )
        year = context.item_meta.year(item_id)
        matrix[row, FEATURE_INDEX["year"]] = float(year) if year is not None else np.nan
        matrix[row, FEATURE_INDEX["popularity"]] = float(
            context.popularity.get(item_id, 0.0)
        )
        matrix[row, FEATURE_INDEX["avg_rating"]] = context.item_meta.rating(item_id)
        matrix[row, FEATURE_INDEX["vote_count"]] = float(
            context.item_meta.votes(item_id)
        )

    matrix[:, FEATURE_INDEX["n_train"]] = float(context.n_train)
    matrix[:, FEATURE_INDEX["is_cold"]] = float(context.n_train < context.threshold)
    return matrix


def drop_groups(
    matrix: np.ndarray, groups: tuple[str, ...] | list[str]
) -> np.ndarray:
    """Blank every column of the requested feature groups (NaN = missing)."""

    if not groups:
        return matrix
    columns: list[int] = []
    for group in groups:
        if group not in FEATURE_GROUPS:
            raise ValueError(f"unknown feature group: {group}")
        columns.extend(FEATURE_INDEX[name] for name in FEATURE_GROUPS[group])
    result = matrix.copy()
    result[:, columns] = np.nan
    return result


def user_genre_profiles(
    ratings: pd.DataFrame,
    item_meta: ItemMetadataTable,
    min_rating: float = 4.0,
    top_k: int = 5,
) -> dict[Hashable, frozenset[str]]:
    """Top genres per user from their highly rated training items."""

    if ratings.empty:
        return {}
    high = ratings[ratings["rating"] >= min_rating]
    if high.empty:
        return {}
    frame = high[["user_id", "item_id"]].copy()
    frame["genre"] = frame["item_id"].map(
        lambda item_id: tuple(sorted(item_meta.genres_of(item_id)))
    )
    frame = frame.explode("genre").dropna(subset=["genre"])
    if frame.empty:
        return {}
    counts = frame.groupby(["user_id", "genre"]).size()
    profiles: dict[Hashable, frozenset[str]] = {}
    for user_id, series in counts.groupby(level=0, sort=False):
        top = series.sort_values(ascending=False).head(top_k)
        profiles[user_id] = frozenset(
            str(genre) for genre in top.index.get_level_values(1)
        )
    return profiles
