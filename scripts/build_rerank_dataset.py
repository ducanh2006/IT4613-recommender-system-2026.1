"""Build the stage-2 reranker dataset from the hybrid's validation output.

For every validation user we score the full candidate catalog with the four
modules (as ``tune_beta.py`` does), keep the stage-1 top-N by the weighted blend,
and materialise the shared feature matrix. Users are split into val-train /
val-dev so validation is never used for both fitting and early stopping.

Leakage note: the module artifacts are fit on ``split.train`` only, and the
labels come from the validation split (each user's second-to-last interaction),
so the test split stays untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.app.recommender import experiment
from backend.app.recommender.hybrid.rerank_features import (
    FEATURE_NAMES,
    RerankContext,
    build_features,
    user_genre_profiles,
)
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.hybrid.weighted import combine
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from evaluation.splits import build_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the reranker dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument(
        "--out", type=Path, default=experiment.HYBRID_RESULTS_DIR / "rerank_dataset.npz"
    )
    parser.add_argument("--top-n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--min-gate-recall", type=float, default=0.90)
    args = parser.parse_args()

    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, **experiment.split_kwargs())
    if split.validation is None:
        raise SystemExit("leave-one-out split has no validation ratings")

    hybrid = HybridRecommender(
        artifacts_dir=Path(args.artifacts_dir), seed=args.seed, max_candidates=None
    )
    hybrid.fit(split.train, split.validation, load_only=True)
    beta = {"cf": hybrid.beta[0], "seq": hybrid.beta[1], "cb": hybrid.beta[2]}
    profiles = user_genre_profiles(split.train.ratings, hybrid.item_meta)
    catalog = tuple(sorted(split.train.items, key=str))

    rows: list[np.ndarray] = []
    grades: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[int] = []
    gate_total = 0
    gate_hits = 0

    for user_id, group in split.validation.ratings.groupby("user_id", sort=True):
        n_train = int(hybrid.n_train.get(user_id, 0))
        if n_train < hybrid.threshold:
            continue
        rating_by_item = {
            row.item_id: float(row.rating) for row in group.itertuples(index=False)
        }
        relevant = {
            item_id for item_id, rating in rating_by_item.items() if rating >= 4.0
        }
        if not relevant:
            continue
        seen = hybrid.seen_items.get(user_id, frozenset())
        candidates = tuple(item for item in catalog if item not in seen)
        if not candidates:
            continue
        arrays = hybrid.module_scores(user_id, candidates)
        if not arrays:
            continue
        combined = combine(arrays, beta)
        if combined is None:
            continue
        kb_scores = hybrid.kb.score_candidates(user_id, candidates)
        order = np.argsort(-combined, kind="mergesort")[: args.top_n]
        top_items = [candidates[index] for index in order]

        gate_total += 1
        if any(item in relevant for item in top_items):
            gate_hits += 1

        context = RerankContext(
            item_meta=hybrid.item_meta,
            popularity=hybrid.popularity_scores,
            genre_profile=profiles.get(user_id, frozenset()),
            n_train=n_train,
            threshold=hybrid.threshold,
        )
        matrix = build_features(candidates, arrays, kb_scores, context, beta)
        rows.append(matrix[order].astype(np.float32))
        grades.append(
            np.array(
                [max(rating_by_item.get(item, 0.0) - 3.0, 0.0) for item in top_items],
                dtype=np.int8,
            )
        )
        labels.append(
            np.array([1 if item in relevant else 0 for item in top_items], dtype=np.int8)
        )
        user_ids.append(int(user_id))

    if not rows:
        raise SystemExit("no users produced reranker rows")

    gate_recall = gate_hits / gate_total if gate_total else 0.0
    print(f"candidate recall@{args.top_n}: {gate_recall:.4f} ({gate_hits}/{gate_total})")
    if gate_recall < args.min_gate_recall:
        print(
            f"WARNING: gate recall {gate_recall:.4f} < {args.min_gate_recall}; "
            "increase --top-n before training"
        )

    rng = np.random.default_rng(args.seed)
    n_users = len(rows)
    shuffled = rng.permutation(n_users)
    n_train = max(1, int(round(args.train_frac * n_users)))
    train_users = sorted(int(index) for index in shuffled[:n_train])
    dev_users = sorted(int(index) for index in shuffled[n_train:])

    def stack(indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        matrix = np.concatenate([rows[index] for index in indices], axis=0)
        grade = np.concatenate([grades[index] for index in indices])
        label = np.concatenate([labels[index] for index in indices])
        sizes = np.array([len(grades[index]) for index in indices], dtype=np.int32)
        return matrix, grade, label, sizes

    x_train, grade_train, label_train, sizes_train = stack(train_users)
    x_dev, grade_dev, label_dev, sizes_dev = stack(dev_users)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x_train=x_train,
        grade_train=grade_train,
        label_train=label_train,
        group_sizes_train=sizes_train,
        x_dev=x_dev,
        grade_dev=grade_dev,
        label_dev=label_dev,
        group_sizes_dev=sizes_dev,
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
        user_ids_train=np.asarray([user_ids[i] for i in train_users], dtype=np.int64),
        user_ids_dev=np.asarray([user_ids[i] for i in dev_users], dtype=np.int64),
        gate_total=np.asarray(gate_total),
        gate_hits=np.asarray(gate_hits),
        top_n=np.asarray(args.top_n),
    )
    summary = {
        "users": n_users,
        "train_users": len(train_users),
        "dev_users": len(dev_users),
        "top_n": args.top_n,
        "gate_recall": gate_recall,
        "rows_train": int(x_train.shape[0]),
        "rows_dev": int(x_dev.shape[0]),
        "positive_rate": float(label_train.mean()),
        "features": list(FEATURE_NAMES),
    }
    (args.out.with_suffix(".json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
