from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender import experiment
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.hybrid.weighted import combine
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from backend.app.recommender.models.artifacts import train_split_hash, write_config
from evaluation.metrics import ndcg_at_k
from evaluation.splits import build_split

GRID_VALUES = [round(0.1 * step, 1) for step in range(11)]
BETA_GRID_COLUMNS = (
    "beta_cf",
    "beta_seq",
    "beta_cb",
    "val_ndcg@10",
    "val_recall@10",
    "val_hit@10",
    experiment.RUN_ID_COLUMN,
)
MIN_TUNED_USERS = 100


def beta_grid() -> list[tuple[float, float, float]]:
    return [
        (cf, seq, round(1.0 - cf - seq, 1) + 0.0)
        for cf, seq in itertools.product(GRID_VALUES, GRID_VALUES)
        if cf + seq <= 1.0 + 1e-9
    ]


def _scopes_hash() -> str | None:
    path = experiment.VERIFICATION_DIR / "scopes.json"
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_val_cache(
    hybrid: HybridRecommender,
    validation,
    train,
    catalog: tuple,
    threshold: int,
) -> list[dict]:
    seen_by_user = train.user_items()
    n_train = train.ratings.groupby("user_id").size().to_dict()
    cache: list[dict] = []
    for user_id, group in validation.ratings.groupby("user_id", sort=True):
        if int(n_train.get(user_id, 0)) < threshold:
            continue
        seen = seen_by_user.get(user_id, frozenset())
        candidates = tuple(item for item in catalog if item not in seen)
        if not candidates:
            continue
        arrays = hybrid.module_scores(user_id, candidates)
        if not arrays:
            continue
        grades = {
            row.item_id: max(float(row.rating) - 3.0, 0.0)
            for row in group.itertuples(index=False)
        }
        relevant = {
            row.item_id
            for row in group.itertuples(index=False)
            if float(row.rating) >= 4.0
        }
        if not relevant:
            continue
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


def eligible_entries(cache: list[dict]) -> list[dict]:
    """β only applies to users for whom all three Tier-3 modules scored."""

    return [
        entry
        for entry in cache
        if {"cf", "seq", "cb"}.issubset(entry["arrays"].keys())
    ]


def score_beta(
    cache: list[dict], beta: tuple[float, float, float], k: int
) -> tuple[float, float, float, int]:
    beta_map = {"cf": beta[0], "seq": beta[1], "cb": beta[2]}
    ndcg_values: list[float] = []
    recall_values: list[float] = []
    hit_values: list[float] = []
    for entry in cache:
        combined = combine(entry["arrays"], beta_map)
        if combined is None:
            continue
        order = np.argsort(-combined)[:k]
        recommended = [entry["candidates"][index] for index in order]
        ndcg_values.append(ndcg_at_k(recommended, entry["grades"], k))
        relevant = entry["relevant"]
        hits = sum(1 for item in recommended if item in relevant)
        recall_values.append(hits / len(relevant) if relevant else 0.0)
        hit_values.append(1.0 if hits else 0.0)
    count = len(ndcg_values)
    return (
        float(np.mean(ndcg_values)) if count else 0.0,
        float(np.mean(recall_values)) if count else 0.0,
        float(np.mean(hit_values)) if count else 0.0,
        count,
    )


def build_val_scores(
    cache: list[dict],
    catalog: tuple,
    hybrid: HybridRecommender,
) -> dict[str, np.ndarray]:
    position = {item_id: index for index, item_id in enumerate(catalog)}
    n_users = len(cache)
    n_items = len(catalog)
    mask = np.zeros((n_users, n_items), dtype=bool)
    cf = np.full((n_users, n_items), np.nan, dtype=np.float32)
    seq = np.full((n_users, n_items), np.nan, dtype=np.float32)
    cb = np.full((n_users, n_items), np.nan, dtype=np.float32)
    kb_utility = np.full((n_users, n_items), np.nan, dtype=np.float32)
    has_cf = np.zeros(n_users, dtype=bool)
    has_seq = np.zeros(n_users, dtype=bool)
    has_cb = np.zeros(n_users, dtype=bool)
    user_ids = []
    for row, entry in enumerate(cache):
        user_ids.append(entry["user_id"])
        candidates = entry["candidates"]
        columns = np.asarray([position[item] for item in candidates], dtype=int)
        mask[row, columns] = True
        for name, target in (("cf", cf), ("seq", seq), ("cb", cb)):
            if name in entry["arrays"]:
                target[row, columns] = entry["arrays"][name]
        has_cf[row] = "cf" in entry["arrays"]
        has_seq[row] = "seq" in entry["arrays"]
        has_cb[row] = "cb" in entry["arrays"]
        utility = hybrid.kb.score_candidates(entry["user_id"], candidates)
        kb_utility[row, columns] = [utility.get(item, np.nan) for item in candidates]
    return {
        "user_ids": np.asarray(user_ids),
        "catalog": np.asarray(list(catalog)),
        "mask": mask,
        "cf": cf,
        "seq": seq,
        "cb": cb,
        "has_cf": has_cf,
        "has_seq": has_seq,
        "has_cb": has_cb,
        "kb_utility": kb_utility,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search beta on the validation split")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument("--out", type=Path, default=experiment.TUNING_DIR)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-tuned-users", type=int, default=MIN_TUNED_USERS)
    parser.add_argument("--reuse-artifacts", action="store_true")
    args = parser.parse_args()

    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, **experiment.split_kwargs())
    if split.validation is None:
        raise SystemExit("Leave-one-out split has no validation ratings")

    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    run_id = experiment.new_run_id()
    hybrid = HybridRecommender(
        artifacts_dir=artifacts_dir,
        seed=args.seed,
        max_candidates=None,
    )
    hybrid.fit(
        split.train,
        split.validation,
        force_retrain=not args.reuse_artifacts,
        load_only=args.reuse_artifacts,
    )

    if dataset.item_features is not None:
        features = dataset.item_features
        lookup = {item_id: index for index, item_id in enumerate(features.item_ids)}
        order = [lookup[item_id] for item_id in dataset.id_map.item_ids]
        np.savez_compressed(
            artifacts_dir / "content_features.npz",
            matrix=features.matrix[order],
            feature_names=np.asarray(features.feature_names, dtype=str),
            item_ids=np.asarray(list(dataset.id_map.item_ids), dtype=np.int64),
        )

    catalog = tuple(sorted(split.train.items, key=str))
    cache = build_val_cache(hybrid, split.validation, split.train, catalog, hybrid.threshold)
    tuned = eligible_entries(cache)
    if len(tuned) < args.min_tuned_users:
        raise SystemExit(
            f"only {len(tuned)} users have all 3 modules (minimum {args.min_tuned_users})"
        )

    val_scores = build_val_scores(cache, catalog, hybrid)
    np.savez(artifacts_dir / "val_scores.npz", **val_scores)

    rows = []
    best: tuple[float, tuple[float, float, float]] | None = None
    for beta in beta_grid():
        ndcg, recall, hit, count = score_beta(tuned, beta, args.k)
        rows.append(
            {
                "beta_cf": beta[0],
                "beta_seq": beta[1],
                "beta_cb": beta[2],
                "val_ndcg@10": ndcg,
                "val_recall@10": recall,
                "val_hit@10": hit,
                experiment.RUN_ID_COLUMN: run_id,
            }
        )
        key = (ndcg, beta[0], beta[1], beta[2])
        if best is None or key > best[0]:
            best = (key, beta)

    grid = pd.DataFrame(rows).loc[:, BETA_GRID_COLUMNS].sort_values(
        ["val_ndcg@10", "beta_cf", "beta_seq", "beta_cb"],
        ascending=[False, False, False, False],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(Path(args.out) / "beta_grid.csv", index=False)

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
        "run_id": run_id,
        "train_split_hash": train_split_hash(split.train),
        "n_users_tuned": len(tuned),
        "created": pd.Timestamp.now("UTC").isoformat(),
    }
    (artifacts_dir / "beta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    config = write_config(
        artifacts_dir / "config.json",
        dataset,
        split_dataset=split.train,
        hyperparameters={
            "lightgcn": {
                "dim": hybrid.cf.dim,
                "layers": hybrid.cf.layers,
                "epochs": hybrid.cf.epochs,
            },
            "sasrec": {
                "maxlen": hybrid.seq.maxlen,
                "hidden": hybrid.seq.hidden,
                "blocks": hybrid.seq.blocks,
                "epochs": hybrid.seq.epochs,
            },
            "beta": list(best_beta),
            "min_tuned_users": args.min_tuned_users,
        },
        seed=args.seed,
        run_id=run_id,
        scopes_hash=_scopes_hash(),
    )
    print(
        f"Best beta: cf={best_beta[0]} seq={best_beta[1]} cb={best_beta[2]} "
        f"val_ndcg@10={payload['val_ndcg@10']:.4f} (users={len(tuned)}) run={run_id}"
    )


if __name__ == "__main__":
    main()
