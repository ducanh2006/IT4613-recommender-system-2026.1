from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.hybrid.weighted import combine
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from evaluation.metrics import ndcg_at_k
from evaluation.splits import build_split

GRID_VALUES = [round(0.1 * step, 1) for step in range(11)]


def beta_grid() -> list[tuple[float, float, float]]:
    return [
        (cf, seq, round(1.0 - cf - seq, 1) + 0.0)
        for cf, seq in itertools.product(GRID_VALUES, GRID_VALUES)
        if cf + seq <= 1.0 + 1e-9
    ]


def build_val_cache(
    hybrid: HybridRecommender,
    validation,
    train,
    catalog: tuple,
) -> list[dict]:
    seen_by_user = train.user_items()
    cache: list[dict] = []
    for user_id, group in validation.ratings.groupby("user_id", sort=True):
        seen = seen_by_user.get(user_id, frozenset())
        candidates = tuple(item for item in catalog if item not in seen)
        if not candidates:
            continue
        arrays = hybrid._candidate_scores(user_id, candidates)
        grades = {
            row.item_id: max(float(row.rating) - 3.0, 0.0)
            for row in group.itertuples(index=False)
        }
        relevant = {
            row.item_id
            for row in group.itertuples(index=False)
            if float(row.rating) >= 4.0
        }
        cache.append(
            {
                "user_id": user_id,
                "candidates": candidates,
                "arrays": arrays,
                "grades": grades,
                "relevant": relevant,
            }
        )
    return cache


def score_beta(cache: list[dict], beta: tuple[float, float, float], k: int) -> tuple[float, float, float]:
    beta_map = {"cf": beta[0], "seq": beta[1], "cb": beta[2]}
    ndcg_values: list[float] = []
    recall_values: list[float] = []
    hit_values: list[float] = []
    for entry in cache:
        arrays = entry["arrays"]
        if not arrays:
            continue
        combined = combine(arrays, beta_map)
        order = np.argsort(-combined)[:k]
        recommended = [entry["candidates"][idx] for idx in order]
        ndcg_values.append(ndcg_at_k(recommended, entry["grades"], k))
        relevant = entry["relevant"]
        hits = sum(1 for item in recommended if item in relevant)
        recall_values.append(hits / len(relevant) if relevant else 0.0)
        hit_values.append(1.0 if hits else 0.0)
    return (
        float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        float(np.mean(recall_values)) if recall_values else 0.0,
        float(np.mean(hit_values)) if hit_values else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search beta on the validation split")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/ml-1m"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("backend/artifacts/hybrid"))
    parser.add_argument("--out", type=Path, default=Path("results/tuning"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, protocol="leave_one_out", seed=args.seed)
    if split.validation is None:
        raise SystemExit("Leave-one-out split has no validation ratings")

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    hybrid = HybridRecommender(artifacts_dir=args.artifacts_dir, seed=args.seed)
    hybrid.fit(split.train, split.validation)

    catalog = tuple(sorted(split.train.items, key=str))
    cache = build_val_cache(hybrid, split.validation, split.train, catalog)
    np.savez_compressed(
        args.artifacts_dir / "val_scores.npz",
        n_users=len(cache),
        note=np.array("per-user candidate scores cached for beta search"),
    )

    rows = []
    best: tuple[float, tuple[float, float, float]] | None = None
    for beta in beta_grid():
        ndcg, recall, hit = score_beta(cache, beta, args.k)
        rows.append(
            {
                "beta_cf": beta[0],
                "beta_seq": beta[1],
                "beta_cb": beta[2],
                "val_ndcg@10": ndcg,
                "val_recall@10": recall,
                "val_hit@10": hit,
            }
        )
        key = (ndcg, beta[0], beta[1], beta[2])
        if best is None or key > best[0]:
            best = (key, beta)

    grid = pd.DataFrame(rows).sort_values(
        ["val_ndcg@10", "beta_cf", "beta_seq", "beta_cb"],
        ascending=[False, False, False, False],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(args.out / "beta_grid.csv", index=False)

    best_beta = best[1]
    best_row = grid.iloc[0]
    payload = {
        "beta_cf": float(best_beta[0]),
        "beta_seq": float(best_beta[1]),
        "beta_cb": float(best_beta[2]),
        "val_ndcg@10": float(best_row["val_ndcg@10"]),
        "split": "leave_one_out",
        "k": args.k,
        "relevance_threshold": 4.0,
        "seed": args.seed,
        "created": pd.Timestamp.now("UTC").isoformat(),
    }
    (args.artifacts_dir / "beta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Best beta: cf={best_beta[0]} seq={best_beta[1]} cb={best_beta[2]} "
          f"val_ndcg@10={payload['val_ndcg@10']:.4f}")


if __name__ == "__main__":
    main()