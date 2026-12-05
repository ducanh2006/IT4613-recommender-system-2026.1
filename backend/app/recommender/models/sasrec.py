from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Hashable, Iterator, Mapping, Sequence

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
from .artifacts import ArtifactMismatchError, idmap_hash, validate_sidecar, write_sidecar


class SASRecRecommender(BaseRecommender):
    name = "sasrec"
    version = "1.0.0"
    capabilities = make_capabilities()

    def __init__(
        self,
        maxlen: int = 50,
        hidden: int = 64,
        heads: int = 2,
        blocks: int = 2,
        ffn: int = 128,
        dropout: float = 0.2,
        epochs: int = 30,
        lr: float = 1e-3,
        batch: int = 256,
        patience: int = 5,
        seed: int = 42,
        artifact_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.maxlen = int(maxlen)
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.blocks = int(blocks)
        self.ffn = int(ffn)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch = int(batch)
        self.patience = int(patience)
        self.seed = int(seed)
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None
        self.user_index: dict[Hashable, int] = {}
        self.item_index: dict[Hashable, int] = {}
        self.user_sequences: dict[int, list[int]] = {}
        self._inference_sequences: dict[Hashable, list[int]] | None = None
        self._model = None
        self._device = "cpu"
        self.n_items = 0

    def fit(
        self,
        data: Dataset,
        validation: Dataset | None = None,
        *,
        force_retrain: bool = False,
        load_only: bool = False,
    ) -> "SASRecRecommender":
        super().fit(data, validation)
        self._fit_popularity(data)
        if self.artifact_path is not None and self.artifact_path.exists() and not force_retrain:
            try:
                self._load_artifact(data)
                return self
            except ArtifactMismatchError:
                if load_only:
                    raise
        if load_only:
            raise FileNotFoundError(f"sasrec artifact is missing or invalid: {self.artifact_path}")
        self._train(data, validation)
        if self.artifact_path is not None:
            self._save_artifact(data)
        return self

    def _build_sequences(self, data: Dataset) -> None:
        id_map = data.id_map
        self.user_index = dict(id_map.user_to_idx)
        self.item_index = dict(id_map.item_to_idx)
        self.known_items = tuple(id_map.item_ids)
        ordered = data.ratings.sort_values(
            ["user_id", "timestamp", "item_id"], kind="mergesort"
        )
        sequences: dict[int, list[int]] = {}
        for user_idx, group in ordered.groupby("user_id", sort=False):
            item_indices = [
                int(id_map.item_to_idx[item_id]) for item_id in group["item_id"].tolist()
            ]
            sequences[int(id_map.user_to_idx[user_idx])] = item_indices
        self.user_sequences = sequences

    def _train(self, data: Dataset, validation: Dataset | None) -> None:
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._build_sequences(data)
        n_items = data.id_map.n_items
        self.n_items = n_items
        self._model = _SASRecModel(
            n_items=n_items,
            maxlen=self.maxlen,
            hidden=self.hidden,
            heads=self.heads,
            blocks=self.blocks,
            ffn=self.ffn,
            dropout=self.dropout,
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        samples: list[tuple[list[int], int]] = []
        for sequence in self.user_sequences.values():
            for position in range(1, len(sequence)):
                start = max(0, position - self.maxlen)
                samples.append((sequence[start:position], sequence[position]))
        if not samples:
            return

        best_ndcg = -1.0
        best_state = None
        stale = 0
        for _ in range(self.epochs):
            self._model.train()
            order = np.random.permutation(len(samples))
            for start in range(0, len(order), self.batch):
                batch_indices = order[start : start + self.batch]
                input_tensors = []
                target_list = []
                for index in batch_indices:
                    inputs, target = samples[int(index)]
                    padded = [0] * (self.maxlen - len(inputs)) + [value + 1 for value in inputs]
                    input_tensors.append(padded)
                    target_list.append(target + 1)
                x = torch.tensor(input_tensors, dtype=torch.long)
                y = torch.tensor(target_list, dtype=torch.long)
                logits = self._model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if validation is not None and not validation.ratings.empty:
                score = self._validation_ndcg(validation)
                if score > best_ndcg + 1e-6:
                    best_ndcg = score
                    best_state = {
                        outer: {name: tensor.detach().clone() for name, tensor in inner.items()}
                        for outer, inner in self._model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        self._model.eval()

    def _validation_ndcg(self, validation: Dataset) -> float:
        id_map = validation.id_map
        relevant_by_user: dict[int, set[int]] = {}
        for row in validation.ratings.itertuples(index=False):
            if float(row.rating) >= 4.0:
                user_idx = int(id_map.user_to_idx[row.user_id])
                relevant_by_user.setdefault(user_idx, set()).add(
                    int(id_map.item_to_idx[row.item_id])
                )
        values = []
        for user_idx, relevant in relevant_by_user.items():
            sequence = self.user_sequences.get(user_idx, [])
            logits = self._score_user(sequence)
            top = np.argpartition(-logits, min(10, len(logits) - 1))[:10]
            top = top[np.argsort(-logits[top])]
            dcg = 0.0
            for rank, item_idx in enumerate(top, start=1):
                if int(item_idx) in relevant:
                    dcg += 1.0 / math.log2(rank + 1.0)
            idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, min(len(relevant), 10) + 1))
            values.append(dcg / idcg if idcg > 0 else 0.0)
        return float(np.mean(values)) if values else 0.0

    def _score_user(self, sequence: Sequence[int]) -> np.ndarray:
        import torch

        inputs = list(sequence)[-self.maxlen :]
        padded = [0] * (self.maxlen - len(inputs)) + [value + 1 for value in inputs]
        x = torch.tensor([padded], dtype=torch.long)
        with torch.no_grad():
            logits = self._model(x)[0].cpu().numpy()
        return logits[1:]

    def set_inference_sequences(self, sequences: Mapping[Hashable, Sequence[Hashable]]) -> None:
        converted: dict[Hashable, list[int]] = {}
        for user_id, items in sequences.items():
            indices: list[int] = []
            for item_id in items:
                index = self.item_index.get(item_id)
                if index is not None:
                    indices.append(int(index))
            converted[user_id] = indices
        self._inference_sequences = converted

    @contextmanager
    def inference_context(
        self,
        sequences: Mapping[Hashable, Sequence[Hashable]] | None = None,
        seen_items: Mapping[Hashable, frozenset[Hashable]] | None = None,
    ) -> Iterator["SASRecRecommender"]:
        previous_sequences = self._inference_sequences
        previous_seen = self.seen_items
        try:
            if sequences is not None:
                self.set_inference_sequences(sequences)
            if seen_items is not None:
                self.seen_items = dict(seen_items)
            yield self
        finally:
            self._inference_sequences = previous_sequences
            self.seen_items = previous_seen

    def _sequence_for(self, user_id: Hashable) -> list[int]:
        if self._inference_sequences is not None and user_id in self._inference_sequences:
            return list(self._inference_sequences[user_id])
        user_idx = self.user_index.get(user_id)
        return list(self.user_sequences.get(user_idx, [])) if user_idx is not None else []

    def score_candidates(
        self, user_id: Hashable, candidates
    ) -> dict[Hashable, float]:
        if self._model is None:
            return {}
        sequence = self._sequence_for(user_id)
        if not sequence:
            return {}
        logits = self._score_user(sequence)
        scores: dict[Hashable, float] = {}
        for item_id in candidates:
            index = self.item_index.get(item_id)
            if index is not None:
                scores[item_id] = float(logits[index])
        return scores

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        self._check_mode(request)
        if request.mode is RecommendationMode.TRENDING:
            return self._popularity_fallback(request, "trending_fallback")
        candidates = resolve_candidate_items(request, self.known_items, self.seen_items)
        if not candidates or self._model is None:
            return build_result(self.name, self.version, request, [])
        sequence = self._sequence_for(request.user_id)
        if not sequence:
            scores = {item_id: 0.0 for item_id in candidates}
            cold = True
        else:
            logits = self._score_user(sequence)
            scores = {
                item_id: float(logits[self.item_index[item_id]])
                for item_id in candidates
                if item_id in self.item_index
            }
            cold = False
        ranked = rank_scores(scores, request, tie_breakers=self.popularity_scores)
        return build_result(
            self.name,
            self.version,
            request,
            ranked,
            reason="sasrec",
            fallback_used=bool(cold),
        )

    def _save_artifact(self, data: Dataset) -> None:
        assert self.artifact_path is not None and self._model is not None
        import torch

        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self._model.state_dict(),
                "user_ids": list(data.id_map.idx_to_user),
                "item_ids": list(data.id_map.idx_to_item),
                "user_sequences": self.user_sequences,
                "config": {
                    "maxlen": self.maxlen,
                    "hidden": self.hidden,
                    "heads": self.heads,
                    "blocks": self.blocks,
                    "ffn": self.ffn,
                    "dropout": self.dropout,
                    "n_items": self.n_items,
                    "seed": self.seed,
                },
            },
            self.artifact_path,
        )
        write_sidecar(
            self.artifact_path,
            data,
            model=self.name,
            idmap_hash_value=idmap_hash(data),
        )

    def _load_artifact(self, data: Dataset) -> None:
        assert self.artifact_path is not None
        import torch

        validate_sidecar(
            self.artifact_path,
            data,
            idmap_hash_value=idmap_hash(data),
            require_processed=False,
        )
        payload = torch.load(self.artifact_path, map_location="cpu", weights_only=False)
        config = payload["config"]
        self.n_items = int(config["n_items"])
        self._model = _SASRecModel(
            n_items=self.n_items,
            maxlen=int(config["maxlen"]),
            hidden=int(config["hidden"]),
            heads=int(config["heads"]),
            blocks=int(config["blocks"]),
            ffn=int(config["ffn"]),
            dropout=float(config["dropout"]),
        )
        self._model.load_state_dict(payload["state_dict"])
        self._model.eval()
        self.user_index = dict(data.id_map.user_to_idx)
        self.item_index = dict(data.id_map.item_to_idx)
        self.user_sequences = {
            int(key): [int(value) for value in sequence]
            for key, sequence in payload["user_sequences"].items()
        }
        self.known_items = tuple(data.id_map.item_ids)


class _SASRecModel:
    def __init__(self, n_items, maxlen, hidden, heads, blocks, ffn, dropout):
        import torch

        self.n_items = int(n_items)
        self.maxlen = int(maxlen)
        self.item_emb = torch.nn.Embedding(self.n_items + 1, hidden, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(self.maxlen, hidden)
        self.dropout = torch.nn.Dropout(dropout)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=blocks)
        self.hidden = hidden

    def parameters(self):
        return (
            list(self.item_emb.parameters())
            + list(self.pos_emb.parameters())
            + list(self.encoder.parameters())
        )

    def train(self):
        self.item_emb.train()
        self.pos_emb.train()
        self.dropout.train()
        self.encoder.train()

    def eval(self):
        self.item_emb.eval()
        self.pos_emb.eval()
        self.dropout.eval()
        self.encoder.eval()

    def state_dict(self):
        return {
            "item_emb": self.item_emb.state_dict(),
            "pos_emb": self.pos_emb.state_dict(),
            "encoder": self.encoder.state_dict(),
        }

    def load_state_dict(self, state):
        self.item_emb.load_state_dict(state["item_emb"])
        self.pos_emb.load_state_dict(state["pos_emb"])
        self.encoder.load_state_dict(state["encoder"])

    def __call__(self, x):
        import torch

        positions = torch.arange(self.maxlen, device=x.device).unsqueeze(0)
        hidden = self.item_emb(x) + self.pos_emb(positions)
        hidden = self.dropout(hidden)
        mask = torch.triu(
            torch.ones(self.maxlen, self.maxlen, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.encoder(hidden, mask=mask)
        return hidden[:, -1, :] @ self.item_emb.weight.T
