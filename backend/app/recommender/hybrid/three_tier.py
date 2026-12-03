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
from .switching import select_path
from .weighted import combine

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
        max_candidates: int = 2000,
        seed: int = 42,
        artifacts_dir: Path | None = None,
        content_features: str = "tfidf",
    ) -> None:
        super().__init__()
        self.threshold = int(threshold)
        self.max_candidates = int(max_candidates)
        self.seed = int(seed)
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR
        self.content_features = content_features
        self.beta = self._resolve_beta(beta)
        self.constraints: RecommendationConstraints | None = None

        self.cf = LightGCNRecommender(seed=seed, artifact_path=self.artifacts_dir / "lightgcn.pt")
        self.seq = SASRecRecommender(seed=seed, artifact_path=self.artifacts_dir / "sasrec.pt")
        self.cb = ContentBasedRecommender()
        self.kb = KnowledgeBasedRecommender()
        self.item_meta: ItemMetadataTable | None = None
        self.n_train: dict[Hashable, int] = {}

    def _resolve_beta(self, beta: tuple[float, float, float] | None) -> tuple[float, float, float]:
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

    def set_constraints(self, constraints: RecommendationConstraints | None) -> None:
        self.constraints = constraints

    def fit(
        self,
        data: Dataset,
        validation: Dataset | None = None,
    ) -> "HybridRecommender":
        super().fit(data, validation)
        self._fit_popularity(data)
        self.cb.fit(data, validation)
        self.cf.fit(data, validation)
        self.seq.fit(data, validation)
        self.kb.fit(data, validation)
        self.item_meta = self.kb.item_meta
        self.known_items = tuple(data.id_map.item_ids)
        counts = data.ratings.groupby("user_id").size()
        self.n_train = {key: int(value) for key, value in counts.items()}
        return self

    def _candidate_scores(
        self,
        user_id: Hashable | None,
        candidates: tuple[Hashable, ...],
    ) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        if user_id is None:
            return arrays

        cf_scores = self.cf._scores(user_id, candidates)
        if user_id in getattr(self.cf, "trained_users", set()):
            arrays["cf"] = np.array(
                [cf_scores.get(item_id, 0.0) for item_id in candidates], dtype=float
            )

        user_idx = self.seq.user_index.get(user_id)
        sequence = self.seq.user_sequences.get(user_idx, []) if user_idx is not None else []
        if sequence and self.seq._model is not None:
            logits = self.seq._score_user(sequence)
            arrays["seq"] = np.array(
                [
                    float(logits[self.seq.item_index[item_id]])
                    if item_id in self.seq.item_index
                    else 0.0
                    for item_id in candidates
                ],
                dtype=float,
            )

        content_idx = self.cb.user_index.get(user_id)
        if content_idx is not None:
            profile = self.cb.user_profiles[content_idx]
            if np.any(profile):
                arrays["cb"] = np.array(
                    [
                        float(profile @ self.cb.feature_matrix[self.cb.item_index[item_id]])
                        if item_id in self.cb.item_index
                        else 0.0
                        for item_id in candidates
                    ],
                    dtype=float,
                )
        return arrays

    def _cold_kb_scores(self, candidates: tuple[Hashable, ...]) -> dict[Hashable, float]:
        wr = np.array(
            [self.kb.wr_scores.get(item_id, 0.0) for item_id in candidates], dtype=float
        )
        pop = np.array(
            [self.popularity_scores.get(item_id, 0.0) for item_id in candidates], dtype=float
        )
        wr_norm = min_max_normalize(wr)
        pop_norm = min_max_normalize(pop)
        combined = 0.6 * wr_norm + 0.4 * pop_norm
        return {item_id: float(combined[idx]) for idx, item_id in enumerate(candidates)}

    def _sparse_cb_scores(
        self,
        user_id: Hashable,
        candidates: tuple[Hashable, ...],
    ) -> dict[Hashable, float]:
        user_idx = self.cb.user_index.get(user_id)
        if user_idx is None:
            return {item_id: 0.0 for item_id in candidates}
        profile = self.cb.user_profiles[user_idx]
        scores: dict[Hashable, float] = {}
        for item_id in candidates:
            item_idx = self.cb.item_index.get(item_id)
            value = 0.0
            if item_idx is not None:
                value = float(profile @ self.cb.feature_matrix[item_idx])
            scores[item_id] = value
        return scores

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        self._check_mode(request)
        if request.mode is RecommendationMode.TRENDING:
            return self._popularity_fallback(request, "trending_fallback")
        if self.item_meta is None:
            return build_result(self.name, self.version, request, [])

        seen = self.seen_items.get(request.user_id, frozenset()) if request.user_id is not None else frozenset()
        candidates, rejection = cascade_candidates(
            request,
            constraints=self.constraints,
            item_meta=self.item_meta,
            seen_items=seen,
            max_candidates=self.max_candidates,
            utility=self.kb.wr_scores,
        )
        if not candidates:
            return build_result(
                self.name,
                self.version,
                request,
                [],
                reason="cascade:empty_after_constraints",
            )

        n_train = self.n_train.get(request.user_id, 0) if request.user_id is not None else 0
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
            arrays = self._candidate_scores(request.user_id, candidates)
            if not arrays:
                scores = self._cold_kb_scores(candidates)
                reason = "tier2:cold_kb"
                fallback = True
            else:
                beta = {"cf": self.beta[0], "seq": self.beta[1], "cb": self.beta[2]}
                combined = combine(arrays, beta)
                scores = {
                    item_id: round(float(combined[idx]), 6)
                    for idx, item_id in enumerate(candidates)
                }
                reason = (
                    f"tier3:beta={self.beta[0]:.3g}/{self.beta[1]:.3g}/{self.beta[2]:.3g}"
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