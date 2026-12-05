from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..contracts import ItemFeatures

GENRE_COLUMNS: tuple[str, ...] = (
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)

MATURE_TAGS: frozenset[str] = frozenset(
    {
        "violence",
        "sex",
        "nudity",
        "drugs",
        "gore",
        "murder",
        "rape",
        "alcohol",
        "blood",
    }
)

TAG_DF_THRESHOLD = 0.1


@dataclass(frozen=True)
class GenomeTable:
    """Sparse tag-genome relevance table keyed by external movie id."""

    tags: Mapping[int, str]
    scores: Mapping[int, Mapping[int, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", dict(self.tags))
        object.__setattr__(
            self,
            "scores",
            {movie_id: dict(tag_scores) for movie_id, tag_scores in self.scores.items()},
        )

    def tag_name(self, tag_id: int) -> str:
        return self.tags.get(tag_id, str(tag_id))

    def vector(self, movie_id: int) -> dict[int, float]:
        return self.scores.get(movie_id, {})

    def has_genome(self, movie_id: int) -> bool:
        return movie_id in self.scores

    def coverage(self, item_ids: Sequence[int]) -> dict[str, float | int]:
        total = len(item_ids)
        covered = sum(1 for item_id in item_ids if item_id in self.scores)
        return {
            "n_items": total,
            "n_covered": covered,
            "coverage_ratio": (covered / total) if total else 0.0,
        }


def load_genome(
    scores_path: str | Path,
    tags_path: str | Path,
    item_ids: Sequence[int] | None = None,
) -> GenomeTable:
    """Load genome tags/scores, optionally restricted to a movie-id set.

    ``genome-scores.csv`` of ml-25m has ~15M rows. A chunked pandas reader is
    used instead of ``csv.DictReader`` because the pure-Python reader takes
    minutes on that file; filtering still happens before the nested dict is
    built, so memory stays bounded by the ML-1M subset.
    """

    tags_frame = pd.read_csv(tags_path)
    tags = {
        int(row.tagId): str(row.tag)
        for row in tags_frame.itertuples(index=False)
    }

    wanted = set(int(item_id) for item_id in item_ids) if item_ids is not None else None
    scores: dict[int, dict[int, float]] = {}
    reader = pd.read_csv(
        scores_path,
        usecols=["movieId", "tagId", "relevance"],
        dtype={"movieId": "int64", "tagId": "int32", "relevance": "float64"},
        chunksize=1_000_000,
    )
    for chunk in reader:
        if wanted is not None:
            chunk = chunk[chunk["movieId"].isin(wanted)]
        for movie_id, tag_id, relevance in chunk.itertuples(index=False, name=None):
            scores.setdefault(int(movie_id), {})[int(tag_id)] = float(relevance)
    return GenomeTable(tags=tags, scores=scores)


def _mature_tag_ids(genome: GenomeTable) -> set[int]:
    wanted = {name.lower() for name in MATURE_TAGS}
    return {tag_id for tag_id, name in genome.tags.items() if name.lower() in wanted}


def maturity_scores(
    genome: GenomeTable,
    item_ids: Sequence[int],
) -> dict[int, float]:
    """Proxy "adult" score in [0, 1] from mature genome tags, min-max scaled.

    Items without genome get ``NaN`` so the constraint filter can drop them
    only when the user actually sets ``max_maturity``.
    """

    mature_ids = _mature_tag_ids(genome)
    raw: dict[int, float] = {}
    for item_id in item_ids:
        vector = genome.scores.get(item_id)
        if not vector or not mature_ids:
            raw[item_id] = float("nan")
            continue
        values = [relevance for tag_id, relevance in vector.items() if tag_id in mature_ids]
        raw[item_id] = float(np.mean(values)) if values else float("nan")

    finite = [value for value in raw.values() if np.isfinite(value)]
    if not finite:
        return raw
    low = float(min(finite))
    high = float(max(finite))
    if high <= low:
        return {item_id: (0.0 if np.isfinite(value) else value) for item_id, value in raw.items()}
    return {
        item_id: ((value - low) / (high - low) if np.isfinite(value) else value)
        for item_id, value in raw.items()
    }


def _parse_genres(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part for part in text.split("|") if part]


def tfidf_features(
    movies: pd.DataFrame,
    genome: GenomeTable | None,
) -> ItemFeatures:
    """Build a TF-IDF item-feature matrix over genre + genome-tag terms.

    ``movies`` must contain ``item_id``, ``title``, ``year`` and ``genres``
    (``|``-separated). When ``genome`` is ``None`` only genre terms are used.
    """

    item_ids = [int(value) for value in movies["item_id"].tolist()]
    n_items = len(item_ids)

    genre_sets: list[set[str]] = []
    for value in movies["genres"].tolist():
        genre_sets.append({genre for genre in _parse_genres(value) if genre in GENRE_COLUMNS})

    tag_ids: list[int] = sorted(genome.tags) if genome is not None else []
    tag_names: list[str] = [genome.tag_name(tag_id) for tag_id in tag_ids] if genome else []

    feature_names = [f"genre:{genre}" for genre in GENRE_COLUMNS] + [
        f"tag:{name}" for name in tag_names
    ]
    term_index = {name: idx for idx, name in enumerate(feature_names)}

    matrix = np.zeros((n_items, len(feature_names)), dtype=np.float64)

    for row, item_id in enumerate(item_ids):
        for genre in genre_sets[row]:
            matrix[row, term_index[f"genre:{genre}"]] = 1.0
        if genome is not None:
            for tag_id, relevance in genome.scores.get(item_id, {}).items():
                if relevance <= 0.0:
                    continue
                name = genome.tag_name(tag_id)
                matrix[row, term_index[f"tag:{name}"]] = float(relevance)

    document_frequency = np.zeros(len(feature_names), dtype=np.float64)
    for column, genre in enumerate(GENRE_COLUMNS):
        document_frequency[column] = float(
            sum(1 for genres in genre_sets if genre in genres)
        )
    if genome is not None:
        for offset, tag_id in enumerate(tag_ids):
            column = len(GENRE_COLUMNS) + offset
            document_frequency[column] = float(
                sum(
                    1
                    for item_id in item_ids
                    if genome.scores.get(item_id, {}).get(tag_id, 0.0) > TAG_DF_THRESHOLD
                )
            )

    idf = np.log((1.0 + n_items) / (1.0 + document_frequency)) + 1.0
    matrix = matrix * idf[None, :]

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix = matrix / norms

    return ItemFeatures(
        item_ids=tuple(item_ids),
        feature_names=tuple(feature_names),
        matrix=matrix.astype(np.float32),
    )


def lsa_features(features: ItemFeatures, n_components: int = 128, seed: int = 42) -> ItemFeatures:
    """Ablation variant: reduce the TF-IDF matrix with TruncatedSVD + L2 norm."""

    from sklearn.decomposition import TruncatedSVD

    n_components = int(min(n_components, max(1, min(features.matrix.shape) - 1)))
    reducer = TruncatedSVD(n_components=n_components, random_state=seed)
    reduced = reducer.fit_transform(features.matrix)
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    reduced = reduced / norms
    return ItemFeatures(
        item_ids=features.item_ids,
        feature_names=tuple(f"lsa:{idx}" for idx in range(reduced.shape[1])),
        matrix=reduced.astype(np.float32),
    )


def genome_coverage(
    genome: GenomeTable,
    item_ids: Sequence[int],
    ratings: pd.DataFrame,
) -> dict[str, object]:
    """Coverage report used by ``scripts/prepare_ml1m.py``."""

    base = dict(genome.coverage(item_ids))
    covered = {item_id for item_id in item_ids if genome.has_genome(item_id)}
    affected = int(ratings["item_id"].isin(covered).sum())
    counts = ratings["item_id"].value_counts()
    missing = [int(item_id) for item_id in counts.index if int(item_id) not in covered]
    top_missing = missing[:20]
    return {
        **base,
        "n_ratings": int(len(ratings)),
        "n_ratings_covered": affected,
        "ratings_coverage_ratio": (affected / len(ratings)) if len(ratings) else 0.0,
        "top_missing_item_ids": top_missing,
    }