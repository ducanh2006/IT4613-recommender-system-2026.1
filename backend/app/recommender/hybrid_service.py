from __future__ import annotations

import os
from pathlib import Path
from typing import Hashable

from .contracts import RecommendationConstraints, RecommendationMode, RecommendationRequest
from .hybrid.three_tier import HybridRecommender
from .loaders.ml1m import MovieLens1MLoader

DEFAULT_DATA_DIR = Path("data/ml-1m")
DEFAULT_PROCESSED_DIR = Path("data/processed/ml-1m")
DEFAULT_ARTIFACTS_DIR = Path("backend/artifacts/hybrid")


class HybridService:
    """Thin serving seam over the offline hybrid stack.

    Loads the ML-1M dataset and trained artifacts once (lazy singleton) and
    exposes a ``recommend`` call that returns the same JSON shape as the demo
    ``/for-you`` endpoint. Disabled by default; enable with
    ``RECSYS_ENGINE=hybrid_3tier``.
    """

    _instance: "HybridService | None" = None

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.processed_dir = Path(processed_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self._model: HybridRecommender | None = None
        self._titles: dict[Hashable, str] = {}

    @classmethod
    def get_instance(cls) -> "HybridService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        loader = MovieLens1MLoader(self.data_dir, processed_dir=self.processed_dir)
        dataset = loader.load()
        self._titles = dict(dataset.metadata.get("item_titles", {}))
        model = HybridRecommender(artifacts_dir=self.artifacts_dir)
        model.fit(dataset)
        self._model = model

    def recommend(
        self,
        user_id: int,
        top_k: int = 20,
        constraints: RecommendationConstraints | None = None,
    ) -> list[dict]:
        self._ensure_loaded()
        assert self._model is not None
        self._model.set_constraints(constraints)
        request = RecommendationRequest(
            mode=RecommendationMode.PERSONALIZED,
            user_id=user_id,
            top_k=top_k,
        )
        result = self._model.recommend(request)
        return [
            {
                "item_id": item.item_id,
                "title": self._titles.get(item.item_id, str(item.item_id)),
                "score": item.score,
                "rank": item.rank,
                "reason": item.reason,
            }
            for item in result.items
        ]


def is_hybrid_enabled() -> bool:
    return os.environ.get("RECSYS_ENGINE", "").strip() == "hybrid_3tier"