from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import RATING_COLUMNS, Dataset, IdMap, ItemFeatures
from ..features.tag_genome import GenomeTable, maturity_scores, tfidf_features
from ..hashing import hash_processed_dataset

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def _parse_year(title: str) -> int | None:
    match = _YEAR_RE.search(title)
    return int(match.group(1)) if match else None


def _split_genres(value: object) -> frozenset[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    text = str(value).strip()
    if not text:
        return frozenset()
    return frozenset(part for part in text.split("|") if part)


def _coerce_year(value: object, title: str) -> int | None:
    if value is not None and not (isinstance(value, float) and np.isnan(value)):
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    return _parse_year(title)


class MovieLens1MLoader:
    """Loader for MovieLens-1M (raw ``.dat`` or preprocessed CSV/NPZ)."""

    name = "ml-1m"

    def __init__(
        self,
        path: str | Path,
        processed_dir: str | Path | None = None,
        genome: GenomeTable | None = None,
    ) -> None:
        self.path = Path(path)
        self.processed_dir = Path(processed_dir) if processed_dir is not None else None
        self.genome = genome

    def load(self) -> Dataset:
        if self.processed_dir is not None and (self.processed_dir / "ratings.csv").exists():
            return self._load_processed()
        return self._load_raw()

    def read_users(self) -> pd.DataFrame:
        """Read user demographics from raw or processed files (may be empty)."""

        raw = self.path / "users.dat"
        if raw.exists():
            return self._read_users(raw)
        if self.processed_dir is not None:
            processed = self.processed_dir / "users.csv"
            if processed.exists():
                return pd.read_csv(processed)
        return pd.DataFrame(columns=["user_id", "gender", "age", "occupation", "zip"])

    def read_ratings(self) -> pd.DataFrame:
        """Read the raw ML-1M ratings file (public importer seam)."""
        return self._read_ratings(self.path / "ratings.dat")

    def read_movies(self) -> pd.DataFrame:
        """Read the raw ML-1M movies file (public importer seam)."""
        return self._read_movies(self.path / "movies.dat")

    def _load_processed(self) -> Dataset:
        assert self.processed_dir is not None
        ratings = pd.read_csv(self.processed_dir / "ratings.csv")
        ratings = ratings.loc[:, list(RATING_COLUMNS)].dropna()
        ratings["user_id"] = ratings["user_id"].astype(int)
        ratings["item_id"] = ratings["item_id"].astype(int)
        ratings["rating"] = ratings["rating"].astype(float)
        ratings["timestamp"] = ratings["timestamp"].astype(int)
        ratings = ratings.sort_values(
            ["timestamp", "user_id", "item_id"], kind="mergesort"
        ).reset_index(drop=True)

        movies = pd.read_csv(self.processed_dir / "movies.csv")
        movies["item_id"] = movies["item_id"].astype(int)
        if "maturity" not in movies.columns:
            movies["maturity"] = np.nan

        features = self._load_features(movies)
        users = self.read_users()
        return self._build_dataset(ratings, movies, features, users)

    def _load_features(self, movies: pd.DataFrame) -> ItemFeatures | None:
        assert self.processed_dir is not None
        npz_path = self.processed_dir / "item_features.npz"
        names_path = self.processed_dir / "feature_names.json"
        if npz_path.exists():
            payload = np.load(npz_path, allow_pickle=False)
            matrix = np.asarray(payload["matrix"], dtype=np.float32)
            if "feature_names" in payload:
                feature_names = tuple(str(value) for value in payload["feature_names"].tolist())
            elif names_path.exists():
                feature_names = tuple(json.loads(names_path.read_text(encoding="utf-8")))
            else:
                feature_names = tuple(f"feature_{index}" for index in range(matrix.shape[1]))
            movie_ids = tuple(int(value) for value in movies["item_id"].tolist())
            if "item_ids" in payload:
                stored_ids = tuple(int(value) for value in payload["item_ids"].tolist())
                position = {item_id: index for index, item_id in enumerate(stored_ids)}
                matrix = matrix[[position[item_id] for item_id in movie_ids]]
            return ItemFeatures(item_ids=movie_ids, feature_names=feature_names, matrix=matrix)
        return tfidf_features(movies, self.genome)

    def _load_raw(self) -> Dataset:
        ratings = self._read_ratings(self.path / "ratings.dat")
        movies = self._read_movies(self.path / "movies.dat")
        users = self.read_users()
        if self.genome is not None:
            scores = maturity_scores(self.genome, movies["item_id"].tolist())
            movies = movies.copy()
            movies["maturity"] = [scores.get(int(item_id), np.nan) for item_id in movies["item_id"]]
        else:
            movies = movies.copy()
            movies["maturity"] = np.nan
        features = tfidf_features(movies, self.genome)
        return self._build_dataset(ratings, movies, features, users)

    def _build_dataset(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        features: ItemFeatures | None,
        users: pd.DataFrame | None = None,
    ) -> Dataset:
        user_ids = tuple(sorted(ratings["user_id"].unique().tolist()))
        item_ids = tuple(sorted(ratings["item_id"].unique().tolist()))
        id_map = IdMap.from_ids(user_ids, item_ids)

        titles = {int(row.item_id): str(row.title) for row in movies.itertuples(index=False)}
        years = {
            int(row.item_id): _coerce_year(getattr(row, "year", None), str(row.title))
            for row in movies.itertuples(index=False)
        }
        genres = {
            int(row.item_id): _split_genres(getattr(row, "genres", None))
            for row in movies.itertuples(index=False)
        }
        maturity = {
            int(row.item_id): _coerce_maturity(getattr(row, "maturity", None))
            for row in movies.itertuples(index=False)
        }

        metadata: dict[str, object] = {
            "rating_min": 1.0,
            "rating_max": 5.0,
            "item_titles": titles,
            "release_years": years,
            "item_genres": genres,
            "item_maturity": maturity,
        }
        if users is not None and not users.empty:
            metadata["user_demographics"] = {
                int(row.user_id): {
                    "gender": getattr(row, "gender", None),
                    "age": int(row.age) if getattr(row, "age", None) is not None else None,
                    "occupation": int(row.occupation)
                    if getattr(row, "occupation", None) is not None
                    else None,
                    "zip": getattr(row, "zip", None),
                }
                for row in users.itertuples(index=False)
            }

        dataset = Dataset(
            name=self.name,
            ratings=ratings,
            id_map=id_map,
            item_features=features,
            metadata=metadata,
        )
        dataset.metadata["processed_data_hash"] = hash_processed_dataset(dataset)
        return dataset

    @staticmethod
    def _read_ratings(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(
            path,
            sep="::",
            names=list(RATING_COLUMNS),
            encoding="latin-1",
            engine="python",
        )
        frame["user_id"] = frame["user_id"].astype(int)
        frame["item_id"] = frame["item_id"].astype(int)
        frame["rating"] = frame["rating"].astype(float)
        frame["timestamp"] = frame["timestamp"].astype(int)
        return frame.sort_values(
            ["timestamp", "user_id", "item_id"], kind="mergesort"
        ).reset_index(drop=True)

    @staticmethod
    def _read_movies(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(
            path,
            sep="::",
            names=["item_id", "title", "genres"],
            encoding="latin-1",
            engine="python",
        )
        frame["item_id"] = frame["item_id"].astype(int)
        return frame.drop_duplicates("item_id").reset_index(drop=True)

    @staticmethod
    def _read_users(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(
            path,
            sep="::",
            names=["user_id", "gender", "age", "occupation", "zip"],
            encoding="latin-1",
            engine="python",
        )
        frame["user_id"] = frame["user_id"].astype(int)
        return frame


def _coerce_maturity(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
