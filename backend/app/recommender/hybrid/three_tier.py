from __future__ import annotations

import json
from pathlib import Path
from typing import Hashable

import numpy as np

from ..contracts import (
    Dataset,
    ItemMetadataTable,
    RecommendationConstraints,
    RecommendationMode,
    RecommendationRequest,
    RecommendationResult,
)
from ..models._base import (
    BaseRecommender,
    build_result,
    make_capabilities,
    min_max_normalize,
    rank_scores,
)
from ..models.content_based import ContentBasedRecommender
from ..models.knowledge_based import KnowledgeBasedRecommender
from ..models.lightgcn import LightGCNRecommender
from ..models.sasrec import SASRecRecommender
from .cascade import cascade_candidates
from .rerank_features import (
    RerankContext,
    build_features,
    drop_groups,
    user_genre_profiles,
)
from .switching import select_path
from .weighted import combine

try:
    from ..experiment import ARTIFACTS_DIR as DEFAULT_ARTIFACTS_DIR
except Exception:  # pragma: no cover - keeps old imports working
    DEFAULT_ARTIFACTS_DIR = Path("backend/artifacts/hybrid")


class HybridRecommender(BaseRecommender):
    name = "hybrid_3tier"
    version = "1.0.0"
    capabilities = make_capabilities(
        supported_modes=(RecommendationMode.PERSONALIZED, RecommendationMode.TRENDING)
    )

    def __init__(
        self,
        beta: tuple[float, float, float] | None = None,
        threshold: int = 5,
        max_candidates: int | None = 2000,
        seed: int = 42,
        artifacts_dir: Path | None = None,
        content_features: str = "tfidf",
        reranker_path: Path | None = None,
        rerank_top_n: int = 600,
        rerank_drop_groups: tuple[str, ...] = (),
        *,
        cf: LightGCNRecommender | None = None,
        seq: SASRecRecommender | None = None,
        cb: ContentBasedRecommender | None = None,
        kb: KnowledgeBasedRecommender | None = None,
    ) -> None:
        super().__init__()
        self.threshold = int(threshold)
        if max_candidates is not None and int(max_candidates) < 1:
            raise ValueError("max_candidates must be at least 1 or None")
        self.max_candidates = None if max_candidates is None else int(max_candidates)
        self.seed = int(seed)
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir is not None else Path(DEFAULT_ARTIFACTS_DIR)
        )
        self.content_features = content_features
        self.beta = self._resolve_beta(beta)
        self.reranker_path = (
            Path(reranker_path) if reranker_path is not None else None
        )
        if int(rerank_top_n) < 1:
            raise ValueError("rerank_top_n must be at least 1")
        self.rerank_top_n = int(rerank_top_n)
        self.rerank_drop_groups = tuple(rerank_drop_groups)
        self._reranker = None
        self.user_genre_profile: dict[Hashable, frozenset[str]] = {}
        if self.reranker_path is not None and self.reranker_path.exists():
            import lightgbm as lgb

            self._reranker = lgb.Booster(model_file=str(self.reranker_path))

        self.cf = cf or LightGCNRecommender(
            seed=seed, artifact_path=self.artifacts_dir / "lightgcn.pt"
        )
        self.seq = seq or SASRecRecommender(
            seed=seed, artifact_path=self.artifacts_dir / "sasrec.pt"
        )
        self.cb = cb or ContentBasedRecommender()
        self.kb = kb or KnowledgeBasedRecommender()
        self.item_meta: ItemMetadataTable | None = None
        self.n_train: dict[Hashable, int] = {}

    def _resolve_beta(
        self, beta: tuple[float, float, float] | None
    ) -> tuple[float, float, float]:
        if beta is not None:
            if len(beta) != 3:
                raise ValueError("beta must be a 3-tuple (cf, seq, cb)")
            total = float(sum(beta))
            if total <= 0.0:
                raise ValueError("beta sum must be positive")
            return (float(beta[0]) / total, float(beta[1]) / total, float(beta[2]) / total)
        beta_path = self.artifacts_dir / "beta.json"
        if beta_path.exists():
            payload = json.loads(beta_path.read_text(encoding="utf-8"))
            return (
                float(payload.get("beta_cf", 1 / 3)),
                float(payload.get("beta_seq", 1 / 3)),
                float(payload.get("beta_cb", 1 / 3)),
            )
        return (1 / 3, 1 / 3, 1 / 3)

    def fit(
        self,
        data: Dataset,
        validation: Dataset | None = None,
        *,
        fit_components: bool = True,
        force_retrain: bool = False,
        load_only: bool = False,
    ) -> "HybridRecommender":
        super().fit(data, validation)
        self._fit_popularity(data)
        if fit_components:
            self.cb.fit(data, validation)
            self.cf.fit(
                data,
                validation,
                force_retrain=force_retrain,
                load_only=load_only,
            )
            self.seq.fit(
                data,
                validation,
                force_retrain=force_retrain,
                load_only=load_only,
            )
            self.kb.fit(data, validation)
        self.item_meta = self.kb.item_meta
        self.user_genre_profile = (
            user_genre_profiles(data.ratings, self.item_meta)
            if self.item_meta is not None
            else {}
        )
        self.known_items = tuple(data.id_map.item_ids)
        counts = data.ratings.groupby("user_id").size()
        self.n_train = {key: int(value) for key, value in counts.items()}
        return self

    def module_scores(
        self,
        user_id: Hashable | None,
        candidates: tuple[Hashable, ...],
    ) -> dict[str, np.ndarray]:
        """Raw per-module scores aligned to ``candidates``.

        Missing candidates are ``np.nan``; modules that cannot score the user
        are omitted entirely. All model access goes through the public
        ``score_candidates`` contract.
        """

        if user_id is None:
            return {}
        arrays: dict[str, np.ndarray] = {}
        for key, module in (("cf", self.cf), ("seq", self.seq), ("cb", self.cb)):
            scores = module.score_candidates(user_id, candidates)
            if not scores:
                continue
            values = np.full(len(candidates), np.nan, dtype=float)
            for index, item_id in enumerate(candidates):
                if item_id in scores:
                    values[index] = float(scores[item_id])
            arrays[key] = values
        return arrays

    def _cold_kb_scores(self, candidates: tuple[Hashable, ...]) -> dict[Hashable, float]:
        wr = np.array(
            [self.kb.weighted_ratings.get(item_id, 0.0) for item_id in candidates],
            dtype=float,
        )
        pop = np.array(
            [self.popularity_scores.get(item_id, 0.0) for item_id in candidates],
            dtype=float,
        )
        wr_norm = min_max_normalize(wr)
        pop_norm = min_max_normalize(pop)
        combined = 0.6 * wr_norm + 0.4 * pop_norm
        return {
            item_id: float(combined[index])
            for index, item_id in enumerate(candidates)
        }

    def _sparse_cb_scores(
        self,
        user_id: Hashable,
        candidates: tuple[Hashable, ...],
    ) -> dict[Hashable, float]:
        scores = self.cb.score_candidates(user_id, candidates)
        return {item_id: float(scores.get(item_id, 0.0)) for item_id in candidates}

    def _rerank(
        self,
        user_id: Hashable,
        candidates: tuple[Hashable, ...],
        arrays: dict[str, np.ndarray],
        combined: np.ndarray,
    ) -> dict[Hashable, float]:
        """Second stage: rescore the stage-1 top-N with the LightGBM model."""

        assert self._reranker is not None and self.item_meta is not None
        kb_scores = self.kb.score_candidates(user_id, candidates)
        context = RerankContext(
            item_meta=self.item_meta,
            popularity=self.popularity_scores,
            genre_profile=self.user_genre_profile.get(user_id, frozenset()),
            n_train=int(self.n_train.get(user_id, 0)),
            threshold=self.threshold,
        )
        matrix = build_features(
            candidates,
            arrays,
            kb_scores,
            context,
            {"cf": self.beta[0], "seq": self.beta[1], "cb": self.beta[2]},
        )
        matrix = drop_groups(matrix, self.rerank_drop_groups)
        order = np.argsort(-np.asarray(combined), kind="mergesort")[
            : self.rerank_top_n
        ]
        predictions = np.asarray(self._reranker.predict(matrix[order]), dtype=float)
        return {
            candidates[int(index)]: round(float(value), 6)
            for index, value in zip(order, predictions)
        }

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        return self._recommend(request, None)

    def recommend_with_constraints(
        self,
        request: RecommendationRequest,
        constraints: RecommendationConstraints | None,
    ) -> RecommendationResult:
        return self._recommend(request, constraints)

    def _recommend(
        self,
        request: RecommendationRequest,
        constraints: RecommendationConstraints | None,
    ) -> RecommendationResult:
        self._check_mode(request)
        if request.mode is RecommendationMode.TRENDING:
            return self._popularity_fallback(request, "trending_fallback")
        if self.item_meta is None:
            return build_result(self.name, self.version, request, [])

        seen = (
            self.seen_items.get(request.user_id, frozenset())
            if request.user_id is not None
            else frozenset()
        )
        candidates, _ = cascade_candidates(
            request,
            constraints=constraints,
            item_meta=self.item_meta,
            seen_items=seen,
            max_candidates=self.max_candidates,
            utility=self.kb.weighted_ratings,
        )
        if not candidates:
            return build_result(
                self.name,
                self.version,
                request,
                [],
                reason="cascade:empty_after_constraints",
            )

        n_train = (
            self.n_train.get(request.user_id, 0)
            if request.user_id is not None
            else 0
        )
        path = select_path(n_train, self.threshold)

        if path == "cold_kb":
            scores = self._cold_kb_scores(candidates)
            reason = "tier2:cold_kb"
            fallback = True
        elif path == "sparse_cb" and request.user_id is not None:
            scores = self._sparse_cb_scores(request.user_id, candidates)
            reason = "tier2:sparse_cb"
            fallback = False
        else:
            arrays = self.module_scores(request.user_id, candidates)
            combined = combine(
                arrays,
                {"cf": self.beta[0], "seq": self.beta[1], "cb": self.beta[2]},
            )
            if combined is None:
                scores = self._cold_kb_scores(candidates)
                reason = "tier2:cold_kb"
                fallback = True
            elif self._reranker is not None:
                scores = self._rerank(request.user_id, candidates, arrays, combined)
                reason = "tier3:rerank"
                fallback = False
            else:
                scores = {
                    item_id: round(float(combined[index]), 6)
                    for index, item_id in enumerate(candidates)
                }
                reason = (
                    f"tier3:beta={self.beta[0]:.3g}/"
                    f"{self.beta[1]:.3g}/{self.beta[2]:.3g}"
                )
                fallback = False

        ranked = rank_scores(scores, request, tie_breakers=self.popularity_scores)
        return build_result(
            self.name,
            self.version,
            request,
            ranked,
            reason=reason,
            fallback_used=bool(fallback),
        )
