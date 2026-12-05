"""Simulated cold-start evaluation for the hybrid stack.

The cohort is a fixed random subset of users with ``n_train >= threshold``.
For each ``k`` in ``COLD_KS`` we keep every non-cohort user unchanged and cut
the cohort history to its last ``k`` interactions. The item catalog stays the
full ``split.train`` catalog for every k so the candidate space is comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender import experiment
from backend.app.recommender.contracts import Dataset
from backend.app.recommender.hybrid.switching import select_path
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from backend.app.recommender.models import (
    ContentBasedRecommender,
    KnowledgeBasedRecommender,
    LightGCNRecommender,
    PopularityRecommender,
    SASRecRecommender,
)
from evaluation.metrics import evaluate_ranking
from evaluation.splits import build_split

COLD_KS = (0, 1, 3, 4)
BASE_COLD_MODELS = (
    "popularity",
    "content_based",
    "knowledge_based",
    "lightgcn",
    "sasrec",
)
COLD_MODELS = BASE_COLD_MODELS + ("hybrid_3tier",)
COLDSTART_COLUMNS = (
    "k_history",
    "model",
    "path",
    "ndcg@10",
    "hit@10",
    "n_users",
    "n_informative",
    "hybrid_vs_best_base_hit_rate_all",
    "hybrid_vs_best_base_hit_rate_informative",
    "routing_branch_hit_rate",
    "best_base_model",
    "approximate",
    experiment.RUN_ID_COLUMN,
)


def select_cohort(
    train: Dataset,
    *,
    size: int = 300,
    threshold: int = 5,
    seed: int = 42,
) -> tuple:
    counts = train.ratings.groupby("user_id").size()
    eligible = sorted(
        (user_id for user_id, count in counts.items() if int(count) >= threshold),
        key=str,
    )
    if len(eligible) <= size:
        # Keep at least one non-cohort user so the k=0 cut is a valid Dataset.
        return tuple(eligible[:-1]) if len(eligible) > 1 else ()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(eligible), size=size, replace=False)
    return tuple(eligible[int(index)] for index in chosen)


def _last_k_items(train: Dataset, user_id, k: int) -> list:
    rows = train.ratings[train.ratings["user_id"] == user_id].sort_values(
        ["timestamp", "item_id"], kind="mergesort"
    )
    return rows.tail(k)["item_id"].tolist() if k > 0 else []


def build_history_cut(train: Dataset, cohort: tuple, k: int) -> Dataset:
    cohort_set = set(cohort)
    other = train.ratings[~train.ratings["user_id"].isin(cohort_set)]
    frames = [other]
    if k > 0:
        frames.extend(
            train.ratings[
                (train.ratings["user_id"] == user_id)
                & train.ratings["item_id"].isin(_last_k_items(train, user_id, k))
            ]
            for user_id in cohort
        )
    keep = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["user_id", "item_id"], keep="last"
    )
    if keep.empty:
        raise ValueError("history cut removed every rating; cohort too large for this dataset")
    return train.subset_preserve_catalog(keep.reset_index(drop=True), name=f"cold-k{k}")


def _router_metrics(
    per_user: dict[str, pd.Series],
    users: list,
    *,
    k: int,
    threshold: int,
) -> dict[str, object]:
    base_series = {name: per_user[name] for name in BASE_COLD_MODELS}
    hybrid = per_user["hybrid_3tier"]
    rows = []
    for user_id in users:
        selected = float(hybrid.get(user_id, float("nan")))
        if not np.isfinite(selected):
            continue
        values = {
            name: float(series.get(user_id, float("nan")))
            for name, series in base_series.items()
        }
        finite = {name: value for name, value in values.items() if np.isfinite(value)}
        if not finite:
            continue
        best_model = max(finite, key=finite.get)
        best = finite[best_model]
        informative = best > 0.0
        hit = selected >= best - 1e-12
        branch = "knowledge_based" if select_path(k, threshold) == "cold_kb" else "content_based"
        branch_value = values.get(branch, float("nan"))
        branch_hit = np.isfinite(branch_value) and branch_value >= best - 1e-12
        rows.append(
            {
                "hit": hit,
                "informative": informative,
                "branch_hit": branch_hit,
                "best_model": best_model,
            }
        )
    all_hits = [row["hit"] for row in rows]
    informative = [row for row in rows if row["informative"]]
    return {
        "n_informative": len(informative),
        "hybrid_vs_best_base_hit_rate_all": float(np.mean(all_hits)) if all_hits else float("nan"),
        "hybrid_vs_best_base_hit_rate_informative": float(
            np.mean([row["hit"] for row in informative])
        )
        if informative
        else float("nan"),
        "routing_branch_hit_rate": float(np.mean([row["branch_hit"] for row in rows]))
        if rows
        else float("nan"),
        "best_base_model": max(
            {row["best_model"] for row in rows},
            key=lambda name: sum(row["best_model"] == name for row in rows),
        )
        if rows
        else "",
    }


def evaluate_cold_cohort(
    dataset: Dataset,
    split,
    *,
    artifacts_dir: Path,
    cold_ks: tuple[int, ...] = COLD_KS,
    cold_epochs: int = 15,
    cohort_size: int = 300,
    seed: int = 42,
    k: int = 10,
    run_id: str | None = None,
) -> pd.DataFrame:
    cohort = select_cohort(split.train, size=cohort_size, seed=seed)
    if not cohort:
        raise ValueError("no eligible cohort users")
    test = split.test.subset(
        split.test.ratings[split.test.ratings["user_id"].isin(cohort)].reset_index(drop=True),
        name="cold-cohort-test",
    )
    catalog = tuple(split.train.items)
    rows: list[dict] = []

    sasrec = SASRecRecommender(
        seed=seed,
        artifact_path=Path(artifacts_dir) / "sasrec.pt",
    ).fit(split.train, load_only=True)

    for k_history in cold_ks:
        reduced = build_history_cut(split.train, cohort, k_history)
        popularity = PopularityRecommender().fit(reduced)
        content = ContentBasedRecommender().fit(reduced)
        kb = KnowledgeBasedRecommender().fit(reduced)
        lightgcn = LightGCNRecommender(
            epochs=cold_epochs, seed=seed, artifact_path=None
        ).fit(reduced)
        sequences = {
            user_id: _last_k_items(split.train, user_id, k_history) for user_id in cohort
        }
        with sasrec.inference_context(sequences, seen_items=reduced.user_items()):
            hybrid = HybridRecommender(
                artifacts_dir=Path(artifacts_dir),
                seed=seed,
                max_candidates=None,
                cf=lightgcn,
                seq=sasrec,
                cb=content,
                kb=kb,
            ).fit(reduced, fit_components=False)
            models = {
                "popularity": popularity,
                "content_based": content,
                "knowledge_based": kb,
                "lightgcn": lightgcn,
                "sasrec": sasrec,
                "hybrid_3tier": hybrid,
            }
            per_user: dict[str, pd.Series] = {}
            for name, model in models.items():
                result = evaluate_ranking(
                    model,
                    test,
                    reduced,
                    k=k,
                    relevance_threshold=4.0,
                    catalog_item_ids=catalog,
                    seed=seed,
                    split_name="cold_sim",
                )
                per_user[name] = result.per_user.set_index("user_id")["ndcg_at_k"]
                metrics = result.global_metrics
                rows.append(
                    {
                        "k_history": k_history,
                        "model": name,
                        "path": select_path(k_history, hybrid.threshold),
                        "ndcg@10": metrics.get("ndcg_at_k", float("nan")),
                        "hit@10": metrics.get("hit_rate_at_k", float("nan")),
                        "n_users": metrics.get("n_users", 0.0),
                        "run_id": run_id,
                    }
                )
        router = _router_metrics(
            per_user,
            list(cohort),
            k=k_history,
            threshold=hybrid.threshold,
        )
        for row in rows:
            if row["k_history"] == k_history:
                row.update(router)
                row["approximate"] = True
    return pd.DataFrame(rows).loc[:, COLDSTART_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulated cold-start evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument("--out", type=Path, default=experiment.COLDSTART_CSV)
    parser.add_argument("--cold-ks", default="0,1,3,4")
    parser.add_argument("--cold-epochs", type=int, default=15)
    parser.add_argument("--cohort-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    if not (args.artifacts_dir / "config.json").exists():
        print("[SKIP] artifacts are not available yet")
        return 2
    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, **experiment.split_kwargs())
    run_id = args.run_id or experiment.new_run_id()
    cold_ks = tuple(int(value) for value in args.cold_ks.split(",") if value.strip())
    frame = evaluate_cold_cohort(
        dataset,
        split,
        artifacts_dir=args.artifacts_dir,
        cold_ks=cold_ks,
        cold_epochs=args.cold_epochs,
        cohort_size=args.cohort_size,
        seed=args.seed,
        run_id=run_id,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"Wrote {len(frame)} cold-start rows to {args.out} (run={run_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
