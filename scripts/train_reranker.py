"""Train the stage-2 LightGBM reranker on the dataset built by
``scripts/build_rerank_dataset.py``.

Rows are grouped per user; ``lambdarank`` optimises NDCG@10 directly on the
graded labels (rating - 3). Early stopping uses the held-out val-dev users,
never the users the model was trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np

from backend.app.recommender import experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the LightGBM reranker")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=experiment.HYBRID_RESULTS_DIR / "rerank_dataset.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=experiment.ARTIFACTS_DIR / "reranker.txt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--early-stopping", type=int, default=60)
    args = parser.parse_args()

    payload = np.load(args.dataset, allow_pickle=False)
    feature_names = [str(name) for name in payload["feature_names"].tolist()]
    x_train = payload["x_train"]
    x_dev = payload["x_dev"]
    grade_train = payload["grade_train"]
    grade_dev = payload["grade_dev"]
    group_sizes_train = payload["group_sizes_train"]
    group_sizes_dev = payload["group_sizes_dev"]

    if int(group_sizes_train.sum()) != x_train.shape[0]:
        raise SystemExit("train group sizes do not match rows")
    if int(group_sizes_dev.sum()) != x_dev.shape[0]:
        raise SystemExit("dev group sizes do not match rows")

    train_set = lgb.Dataset(
        x_train,
        label=grade_train,
        group=group_sizes_train,
        feature_name=feature_names,
        free_raw_data=False,
    )
    dev_set = lgb.Dataset(
        x_dev,
        label=grade_dev,
        group=group_sizes_dev,
        reference=train_set,
        feature_name=feature_names,
        free_raw_data=False,
    )
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambdarank_truncation_level": 10,
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": 0,
    }
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=args.rounds,
        valid_sets=[dev_set],
        valid_names=["dev"],
        callbacks=[
            lgb.early_stopping(args.early_stopping, verbose=True),
            lgb.log_evaluation(50),
        ],
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(args.out))
    importance = sorted(
        zip(feature_names, booster.feature_importance(importance_type="gain")),
        key=lambda pair: pair[1],
        reverse=True,
    )
    summary = {
        "best_iteration": int(booster.best_iteration),
        "best_score": float(booster.best_score.get("dev", {}).get("ndcg@10", float("nan"))),
        "feature_importance_gain": {name: float(value) for name, value in importance},
        "rows_train": int(x_train.shape[0]),
        "rows_dev": int(x_dev.shape[0]),
        "model": str(args.out),
    }
    (args.out.with_suffix(".json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
