from __future__ import annotations

from pathlib import Path
from typing import Hashable

import numpy as np

from ..contracts import (
    Dataset,
    RecommendationMode,
    RecommendationRequest,
    RecommendationResult,
)
from ._base import (
    BaseRecommender,
    build_result,
    make_capabilities,
    rank_scores,
    resolve_candidate_items,
)

DEFAULT_ARTIFACT_DIR = Path("backend/artifacts/hybrid")


class LightGCNRecommender(BaseRecommender):
    name = "lightgcn"
    version = "1.0.0"
    capabilities = make_capabilities()

    def __init__(
        self,
        dim: int = 64,
        layers: int = 3,
        epochs: int = 30,
        lr: float = 1e-3,
        reg: float = 1e-4,
        batch: int = 4096,
        seed: int = 42,
        artifact_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.layers = int(layers)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.reg = float(reg)
        self.batch = int(batch)
        self.seed = int(seed)
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None
        self.user_emb: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.item_emb: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.user_index: dict[Hashable, int] = {}
        self.item_index: dict[Hashable, int] = {}
        self.trained_users: set[int] = set()

    def fit(
        self,
        data: Dataset,
        validation: Dataset | None = None,
    ) -> "LightGCNRecommender":
        super().fit(data, validation)
        self._fit_popularity(data)
        if self.artifact_path is not None and self.artifact_path.exists():
            self._load_artifact()
            return self
        self._train(data)
        if self.artifact_path is not None:
            self._save_artifact()
        return self

    def _interactions(self, data: Dataset) -> tuple[np.ndarray, np.ndarray]:
        id_map = data.id_map
        frame = data.ratings[data.ratings["rating"] >= 4.0]
        user_idx = frame["user_id"].map(id_map.user_to_idx).to_numpy(dtype=int)
        item_idx = frame["item_id"].map(id_map.item_to_idx).to_numpy(dtype=int)
        return user_idx, item_idx

    def _train(self, data: Dataset) -> None:
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        id_map = data.id_map
        n_users, n_items = id_map.n_users, id_map.n_items
        self.user_index = dict(id_map.user_to_idx)
        self.item_index = dict(id_map.item_to_idx)
        self.known_items = tuple(id_map.item_ids)

        user_idx, item_idx = self._interactions(data)
        self.trained_users = set(int(value) for value in np.unique(user_idx)) if len(user_idx) else set()

        device = torch.device("cpu")
        n_nodes = n_users + n_items

        rows = np.concatenate([user_idx, item_idx + n_users, np.arange(n_nodes)])
        cols = np.concatenate([item_idx + n_users, user_idx, np.arange(n_nodes)])
        values = np.ones(len(rows), dtype=np.float32)
        from scipy.sparse import coo_matrix

        adjacency = coo_matrix(
            (values, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32
        ).tocsr()
        degree = np.asarray(adjacency.sum(axis=1)).flatten()
        degree_inv_sqrt = np.zeros_like(degree)
        np.power(degree, -0.5, out=degree_inv_sqrt, where=degree > 0)
        from scipy.sparse import diags

        normalized = diags(degree_inv_sqrt) @ adjacency @ diags(degree_inv_sqrt)
        indices = torch.from_numpy(np.vstack(normalized.nonzero()))
        shape = torch.Size(normalized.shape)
        norm_adj = torch.sparse_coo_tensor(indices, torch.from_numpy(normalized.data.astype(np.float32)), shape).coalesce()

        user_emb = torch.nn.Parameter(
            torch.empty(n_users, self.dim, dtype=torch.float32).normal_(0.0, 0.1)
        )
        item_emb = torch.nn.Parameter(
            torch.empty(n_items, self.dim, dtype=torch.float32).normal_(0.0, 0.1)
        )
        optimizer = torch.optim.Adam(
            [{"params": [user_emb, item_emb]}], lr=self.lr, weight_decay=self.reg
        )

        num_edges = len(user_idx)
        for _ in range(self.epochs):
            if num_edges == 0:
                break
            permutation = torch.from_numpy(np.random.permutation(num_edges))
            for start in range(0, num_edges, self.batch):
                batch = permutation[start : start + self.batch]
                u = user_idx[batch.numpy()]
                i = item_idx[batch.numpy()]
                neg = np.random.randint(0, n_items, size=len(u))
                u_t = torch.from_numpy(u).long()
                i_t = torch.from_numpy(i).long()
                neg_t = torch.from_numpy(neg).long()

                u_emb = self._propagate(user_emb, item_emb, norm_adj, device)
                pos = (u_emb[u_t] * u_emb[i_t + n_users]).sum(dim=1)
                neg_score = (u_emb[u_t] * u_emb[neg_t + n_users]).sum(dim=1)
                loss = -torch.nn.functional.logsigmoid(pos - neg_score).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            final = self._propagate(user_emb, item_emb, norm_adj, device)
        self.user_emb = final[:n_users].cpu().numpy().astype(np.float32)
        self.item_emb = final[n_users:].cpu().numpy().astype(np.float32)

    def _propagate(self, user_emb, item_emb, norm_adj, device):
        import torch

        all_emb = torch.cat([user_emb, item_emb], dim=0)
        embeddings = [all_emb]
        for _ in range(self.layers):
            all_emb = torch.sparse.mm(norm_adj, all_emb)
            embeddings.append(all_emb)
        return torch.stack(embeddings, dim=1).mean(dim=1)

    def _scores(self, user_id: Hashable, candidates) -> dict[Hashable, float]:
        user_idx = self.user_index.get(user_id)
        if user_idx is None or user_idx not in self.trained_users or self.user_emb.size == 0:
            return {item_id: 0.0 for item_id in candidates}
        vector = self.user_emb[user_idx]
        scores: dict[Hashable, float] = {}
        for item_id in candidates:
            item_idx = self.item_index.get(item_id)
            if item_idx is None:
                scores[item_id] = 0.0
            else:
                scores[item_id] = float(vector @ self.item_emb[item_idx])
        return scores

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        self._check_mode(request)
        if request.mode is RecommendationMode.TRENDING:
            return self._popularity_fallback(request, "trending_fallback")
        candidates = resolve_candidate_items(request, self.known_items, self.seen_items)
        if not candidates:
            return build_result(self.name, self.version, request, [])
        scores = self._scores(request.user_id, candidates)
        cold = request.user_id not in self.trained_users
        ranked = rank_scores(scores, request, tie_breakers=self.popularity_scores)
        return build_result(
            self.name,
            self.version,
            request,
            ranked,
            reason="lightgcn",
            fallback_used=bool(cold),
        )

    def _save_artifact(self) -> None:
        assert self.artifact_path is not None
        import torch

        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "user_emb": torch.from_numpy(self.user_emb),
                "item_emb": torch.from_numpy(self.item_emb),
                "user_index": self.user_index,
                "item_index": self.item_index,
                "trained_users": list(self.trained_users),
                "config": {
                    "dim": self.dim,
                    "layers": self.layers,
                    "epochs": self.epochs,
                    "seed": self.seed,
                },
            },
            self.artifact_path,
        )

    def _load_artifact(self) -> None:
        assert self.artifact_path is not None
        import torch

        payload = torch.load(self.artifact_path, map_location="cpu", weights_only=False)
        self.user_emb = payload["user_emb"].numpy().astype(np.float32)
        self.item_emb = payload["item_emb"].numpy().astype(np.float32)
        self.user_index = {key: int(value) for key, value in payload["user_index"].items()}
        self.item_index = {key: int(value) for key, value in payload["item_index"].items()}
        self.trained_users = set(int(value) for value in payload["trained_users"])
        self.known_items = tuple(self.item_index.keys())