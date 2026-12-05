from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Hashable

from . import experiment
from .contracts import (
    RecommendationConstraints,
    RecommendationMode,
    RecommendationRequest,
    RecommendationResult,
)
from .hybrid.three_tier import HybridRecommender
from .loaders.ml1m import MovieLens1MLoader
from .models.artifacts import read_config, train_split_hash
from evaluation.splits import build_split

DEFAULT_DATA_DIR = Path("data/ml-1m")


class HybridService:
    """Thin serving seam over the offline hybrid stack.

    Artifacts are required and loaded with ``load_only=True``; the service never
    trains. The singleton and lazy load are protected by locks, and constraints
    are passed per request (no mutable shared state).
    """

    _instance: "HybridService | None" = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        processed_dir: Path | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.processed_dir = Path(processed_dir) if processed_dir is not None else experiment.PROCESSED_DIR
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else experiment.ARTIFACTS_DIR
        self._model: HybridRecommender | None = None
        self._titles: dict[Hashable, str] = {}
        self._years: dict[Hashable, int | None] = {}
        self._genres: dict[Hashable, frozenset[str]] = {}
        self._meta = None
        self._load_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "HybridService":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        with cls._instance_lock:
            cls._instance = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            required = [
                self.artifacts_dir / "config.json",
                self.artifacts_dir / "beta.json",
                self.artifacts_dir / "lightgcn.pt",
                self.artifacts_dir / "sasrec.pt",
            ]
            missing = [str(path) for path in required if not path.exists()]
            if missing:
                raise RuntimeError(
                    "hybrid artifacts are missing: "
                    + ", ".join(missing)
                    + "; run scripts/tune_beta.py first"
                )
            config = read_config(self.artifacts_dir / "config.json")
            expected = experiment.split_kwargs()
            recorded = config.get("split", {})
            for key in ("protocol", "min_user_ratings", "min_item_ratings", "seed", "cold_user_ratio"):
                if key in recorded and recorded[key] != expected[key]:
                    raise RuntimeError(
                        f"split drift: config.json[{key}]={recorded[key]!r} != {expected[key]!r}"
                    )

            loader = MovieLens1MLoader(self.data_dir, processed_dir=self.processed_dir)
            dataset = loader.load()
            split = build_split(dataset, **expected)
            beta = json.loads((self.artifacts_dir / "beta.json").read_text(encoding="utf-8"))
            if beta.get("train_split_hash") and beta["train_split_hash"] != train_split_hash(split.train):
                raise RuntimeError("beta.json was tuned on a different train split")

            model = HybridRecommender(
                artifacts_dir=self.artifacts_dir, max_candidates=2000
            )
            model.fit(split.train, split.validation, load_only=True)
            self._model = model
            self._titles = dict(dataset.metadata.get("item_titles", {}))
            self._years = dict(dataset.metadata.get("release_years", {}))
            self._genres = dict(dataset.metadata.get("item_genres", {}))
            self._meta = model.kb.item_meta

    @property
    def supported_item_ids(self) -> tuple[int, ...]:
        """Item ids the loaded artifact can score."""
        self._ensure_loaded()
        assert self._model is not None
        return tuple(self._model.known_items)

    @property
    def supported_user_ids(self) -> frozenset[int]:
        """User ids with training interactions in the loaded artifact."""
        self._ensure_loaded()
        assert self._model is not None
        return frozenset(self._model.n_train)

    def recommend_result(
        self,
        user_id: int,
        top_k: int = 20,
        constraints: RecommendationConstraints | None = None,
        *,
        candidate_item_ids: tuple[int, ...] | None = None,
        exclude_item_ids: frozenset[int] = frozenset(),
        model_user_id: int | None = None,
    ) -> RecommendationResult:
        """Return the raw result for adapters that need their own payload."""
        self._ensure_loaded()
        assert self._model is not None
        request = RecommendationRequest(
            mode=RecommendationMode.PERSONALIZED,
            user_id=model_user_id if model_user_id is not None else user_id,
            top_k=top_k,
            candidate_item_ids=candidate_item_ids,
            exclude_item_ids=exclude_item_ids,
        )
        return self._model.recommend_with_constraints(request, constraints)

    def recommend(
        self,
        user_id: int,
        top_k: int = 20,
        constraints: RecommendationConstraints | None = None,
    ) -> list[dict]:
        self._ensure_loaded()
        assert self._model is not None
        result = self.recommend_result(user_id, top_k, constraints)
        payload = []
        for item in result.items:
            meta = self._meta
            payload.append(
                {
                    "id": item.item_id,
                    "item_id": item.item_id,
                    "title": self._titles.get(item.item_id, str(item.item_id)),
                    "overview": None,
                    "release_year": self._years.get(item.item_id),
                    "poster_url": None,
                    "backdrop_url": None,
                    "trailer_youtube_id": None,
                    "duration_minutes": None,
                    "rating_avg": round(meta.rating(item.item_id), 1) if meta is not None else None,
                    "vote_count": meta.votes(item.item_id) if meta is not None else 0,
                    "genres": sorted(self._genres.get(item.item_id, ())),
                    "score": item.score,
                    "predicted_score": item.score,
                    "reason": item.reason,
                    "source": "ml-1m",
                }
            )
        return payload


def is_hybrid_enabled() -> bool:
    return os.environ.get("RECSYS_ENGINE", "").strip() == "hybrid_3tier"
