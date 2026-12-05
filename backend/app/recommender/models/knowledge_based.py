from __future__ import annotations

from typing import Hashable, Iterable

import numpy as np

from ..contracts import (
    Dataset,
    ItemMetadataTable,
    RecommendationConstraints,
    RecommendationMode,
    RecommendationRequest,
    RecommendationResult,
)
from ..features.tag_genome import GENRE_COLUMNS
from ._base import (
    BaseRecommender,
    build_result,
    item_popularity_scores,
    make_capabilities,
    min_max_normalize,
    popularity_stats,
    rank_scores,
    resolve_candidate_items,
)

YEAR_REF = 2000.0


class KnowledgeBasedRecommender(BaseRecommender):
    name = "knowledge_based"
    version = "1.0.0"
    capabilities = make_capabilities(
        supported_modes=(RecommendationMode.PERSONALIZED, RecommendationMode.TRENDING)
    )

    def __init__(self, weights: tuple[float, float, float] = (0.5, 0.3, 0.2)) -> None:
        super().__init__()
        if len(weights) != 3:
            raise ValueError("weights must be a 3-tuple (wr, genre, recency)")
        self.weights = tuple(float(value) for value in weights)
        self.wr_scores: dict[Hashable, float] = {}
        self.recency: dict[Hashable, float] = {}
        self.item_meta: ItemMetadataTable | None = None
        self.user_profiles: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.item_genre_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.user_index: dict[Hashable, int] = {}
        self.item_index: dict[Hashable, int] = {}
        self.year_min: int | None = None

    def fit(
        self,
        data: Dataset,
        validation: Dataset | None = None,
    ) -> "KnowledgeBasedRecommender":
        super().fit(data, validation)
        self._fit_popularity(data)
        id_map = data.id_map
        self.user_index = dict(id_map.user_to_idx)
        self.item_index = dict(id_map.item_to_idx)
        self.known_items = tuple(id_map.item_ids)

        stats = popularity_stats(data)
        raw_wr = item_popularity_scores(stats)
        wr_array = np.array(list(raw_wr.values()), dtype=float)
        wr_norm = min_max_normalize(wr_array)
        self.wr_scores = {
            item_id: float(wr_norm[idx]) for idx, item_id in enumerate(raw_wr)
        }

        years = data.metadata.get("release_years", {})
        genres = data.metadata.get("item_genres", {})
        maturity = data.metadata.get("item_maturity", {})
        titles = data.metadata.get("item_titles", {})
        counts = stats.counts
        means = stats.means
        self.item_meta = ItemMetadataTable(
            item_ids=tuple(id_map.item_ids),
            years={item_id: years.get(item_id) for item_id in id_map.item_ids},
            genres={item_id: genres.get(item_id, frozenset()) for item_id in id_map.item_ids},
            maturity={item_id: maturity.get(item_id) for item_id in id_map.item_ids},
            vote_count={item_id: int(counts.get(item_id, 0)) for item_id in id_map.item_ids},
            avg_rating={item_id: float(means.get(item_id, 0.0)) for item_id in id_map.item_ids},
            titles={item_id: titles.get(item_id, str(item_id)) for item_id in id_map.item_ids},
        )

        known_years = [
            years[item_id]
            for item_id in id_map.item_ids
            if years.get(item_id) is not None
        ]
        self.year_min = int(min(known_years)) if known_years else None
        self.recency = self._compute_recency(id_map.item_ids, years)

        self._build_genre_profiles(data)
        return self

    def _compute_recency(self, item_ids, years) -> dict[Hashable, float]:
        if self.year_min is None:
            return {item_id: 0.0 for item_id in item_ids}
        span = max(YEAR_REF - self.year_min, 1.0)
        recency: dict[Hashable, float] = {}
        for item_id in item_ids:
            year = years.get(item_id)
            if year is None:
                recency[item_id] = 0.0
            else:
                recency[item_id] = float(1.0 - (YEAR_REF - year) / span)
        return recency

    def _build_genre_profiles(self, data: Dataset) -> None:
        id_map = data.id_map
        n_users, n_items = id_map.n_users, id_map.n_items
        item_matrix = np.zeros((n_items, len(GENRE_COLUMNS)), dtype=np.float32)
        for item_id, item_idx in id_map.item_to_idx.items():
            for genre in self.item_meta.genres_of(item_id):
                if genre in GENRE_COLUMNS:
                    item_matrix[item_idx, GENRE_COLUMNS.index(genre)] = 1.0
        norms = np.linalg.norm(item_matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        item_matrix = item_matrix / norms

        profiles = np.zeros((n_users, len(GENRE_COLUMNS)), dtype=np.float32)
        high = data.ratings[data.ratings["rating"] >= 4.0]
        user_idx = high["user_id"].map(id_map.user_to_idx).to_numpy(dtype=int)
        item_idx = high["item_id"].map(id_map.item_to_idx).to_numpy(dtype=int)
        weights = np.maximum(high["rating"].to_numpy(dtype=np.float32) - 3.0, 0.1)
        np.add.at(profiles, user_idx, item_matrix[item_idx] * weights[:, None])
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        profiles = profiles / norms

        self.item_genre_matrix = item_matrix
        self.user_profiles = profiles

    def _utility_scores(
        self,
        user_id: Hashable | None,
        candidates: Iterable[Hashable],
    ) -> dict[Hashable, float]:
        w_wr, w_genre, w_rec = self.weights
        user_idx = self.user_index.get(user_id) if user_id is not None else None
        profile = None
        if user_idx is not None:
            profile = self.user_profiles[user_idx]
            if not np.any(profile):
                profile = None

        if profile is None:
            total = w_wr + w_rec
            if total <= 0.0:
                w_wr, w_rec = 0.5, 0.5
                total = 1.0
            w_wr, w_rec = w_wr / total, w_rec / total
            w_genre = 0.0
        else:
            total = w_wr + w_genre + w_rec
            if total <= 0.0:
                w_wr, w_genre, w_rec = 1 / 3, 1 / 3, 1 / 3
            else:
                w_wr, w_genre, w_rec = w_wr / total, w_genre / total, w_rec / total

        scores: dict[Hashable, float] = {}
        for item_id in candidates:
            item_idx = self.item_index.get(item_id)
            genre_aff = 0.0
            if profile is not None and item_idx is not None:
                genre_aff = float(profile @ self.item_genre_matrix[item_idx])
            value = (
                w_wr * self.wr_scores.get(item_id, 0.0)
                + w_genre * genre_aff
                + w_rec * self.recency.get(item_id, 0.0)
            )
            scores[item_id] = float(value)
        return scores

    @property
    def weighted_ratings(self) -> dict[Hashable, float]:
        """Public read-only view of the train-split weighted ratings."""

        return self.wr_scores

    def score_candidates(self, user_id: Hashable, candidates) -> dict[Hashable, float]:
        return self._utility_scores(user_id, candidates)

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        self._check_mode(request)
        if request.mode is RecommendationMode.TRENDING:
            return self._popularity_fallback(request, "trending_fallback")
        candidates = resolve_candidate_items(request, self.known_items, self.seen_items)
        if not candidates:
            return build_result(self.name, self.version, request, [])
        scores = self._utility_scores(request.user_id, candidates)
        ranked = rank_scores(scores, request, tie_breakers=self.popularity_scores)
        cold = request.user_id not in self.seen_items
        return build_result(
            self.name,
            self.version,
            request,
            ranked,
            reason="knowledge_utility",
            fallback_used=bool(cold),
        )

    def recommend_with_constraints(
        self,
        request: RecommendationRequest,
        constraints: RecommendationConstraints | None = None,
    ) -> RecommendationResult:
        from ..hybrid.cascade import apply_constraints

        if constraints is None or self.item_meta is None:
            return self.recommend(request)
        base = (
            request.candidate_item_ids
            if request.candidate_item_ids is not None
            else self.known_items
        )
        seen = self.seen_items.get(request.user_id, frozenset()) if request.user_id is not None else frozenset()
        candidates, _ = apply_constraints(
            base,
            constraints=constraints,
            item_meta=self.item_meta,
            seen_items=seen,
        )
        scoped = RecommendationRequest(
            mode=request.mode,
            user_id=request.user_id,
            item_id=request.item_id,
            top_k=request.top_k,
            exclude_item_ids=request.exclude_item_ids,
            candidate_item_ids=candidates,
        )
        return self.recommend(scoped)