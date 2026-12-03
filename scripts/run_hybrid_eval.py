from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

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
from evaluation.stats import holm_bonferroni, paired_bootstrap_delta

MODULE_FACTORIES = {
    "popularity": lambda seed: PopularityRecommender(),
    "content_based": lambda seed: ContentBasedRecommender(),
    "knowledge_based": lambda seed: KnowledgeBasedRecommender(),
    "lightgcn": lambda seed: LightGCNRecommender(seed=seed),
    "sasrec": lambda seed: SASRecRecommender(seed=seed),
}


def evaluate_model(model, split, catalog, k, seed):
    model.fit(split.train, split.validation)
    result = evaluate_ranking(
        model,
        split.test,
        split.train,
        k=k,
        relevance_threshold=4.0,
        catalog_item_ids=catalog,
        seed=seed,
        split_name="test",
    )
    return result


def coldstart_cohorts(hybrid, split, catalog, k, seed, cohort_size=300):
    rng = np.random.default_rng(seed)
    users = sorted(split.test.ratings["user_id"].unique().tolist(), key=str)
    if len(users) > cohort_size:
        users = [users[int(idx)] for idx in rng.choice(len(users), size=cohort_size, replace=False)]
    rows = []
    train = split.train
    test = split.test
    for k_history in (0, 1, 3, 4):
        keep_frames = []
        for user_id in users:
            user_rows = train.ratings[train.ratings["user_id"] == user_id].sort_values(
                ["timestamp", "item_id"], kind="mergesort"
            )
            if k_history > 0:
                user_rows = user_rows.tail(k_history)
            keep_frames.append(user_rows)
        reduced = pd.concat(keep_frames, ignore_index=True) if keep_frames else train.ratings.iloc[0:0]
        reduced_dataset = train.subset(reduced, name="cold-sim")
        test_subset = test.ratings[test.ratings["user_id"].isin(users)]
        test_dataset = test.subset(test_subset, name="cold-sim-test")
        for name, factory in MODULE_FACTORIES.items():
            model = factory(seed)
            model.fit(reduced_dataset)
            result = evaluate_ranking(
                model,
                test_dataset,
                reduced_dataset,
                k=k,
                relevance_threshold=4.0,
                catalog_item_ids=catalog,
                seed=seed,
                split_name="cold_sim",
            )
            metrics = result.global_metrics
            rows.append(
                {
                    "k_history": k_history,
                    "model": name,
                    "path": select_path(k_history, hybrid.threshold),
                    "ndcg@10": metrics.get("ndcg_at_k", float("nan")),
                    "hit@10": metrics.get("hit_rate_at_k", float("nan")),
                    "n_users": metrics.get("n_users", 0.0),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the 3-tier hybrid on the test split")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/ml-1m"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("backend/artifacts/hybrid"))
    parser.add_argument("--out", type=Path, default=Path("results/hybrid"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, protocol="leave_one_out", seed=args.seed)
    catalog = tuple(sorted(split.train.items, key=str))

    hybrid = HybridRecommender(artifacts_dir=args.artifacts_dir, seed=args.seed)
    hybrid.fit(split.train, split.validation)
    hybrid_result = evaluate_ranking(
        hybrid, split.test, split.train, k=args.k, relevance_threshold=4.0,
        catalog_item_ids=catalog, seed=args.seed, split_name="test",
    )

    beta_payload = json.loads((args.artifacts_dir / "beta.json").read_text(encoding="utf-8"))
    uniform = HybridRecommender(beta=(1 / 3, 1 / 3, 1 / 3), artifacts_dir=args.artifacts_dir, seed=args.seed)
    uniform.fit(split.train, split.validation)
    uniform_result = evaluate_ranking(
        uniform, split.test, split.train, k=args.k, relevance_threshold=4.0,
        catalog_item_ids=catalog, seed=args.seed, split_name="test",
    )

    rows = []
    per_user = {}
    for name, result in [
        ("hybrid_3tier", hybrid_result),
        ("hybrid_uniform", uniform_result),
    ]:
        per_user[name] = result.per_user.set_index("user_id")["ndcg_at_k"]
        rows.append({"model": name, **result.global_metrics})

    for name, factory in MODULE_FACTORIES.items():
        model = factory(args.seed)
        result = evaluate_model(model, split, catalog, args.k, args.seed)
        per_user[name] = result.per_user.set_index("user_id")["ndcg_at_k"]
        rows.append({"model": name, **result.global_metrics})

    ablations = {}
    for dropped, beta in [
        ("no_cf", (0.0, beta_payload["beta_seq"], beta_payload["beta_cb"])),
        ("no_seq", (beta_payload["beta_cf"], 0.0, beta_payload["beta_cb"])),
        ("no_cb", (beta_payload["beta_cf"], beta_payload["beta_seq"], 0.0)),
    ]:
        model = HybridRecommender(beta=beta, artifacts_dir=args.artifacts_dir, seed=args.seed)
        model.fit(split.train, split.validation)
        result = evaluate_ranking(
            model, split.test, split.train, k=args.k, relevance_threshold=4.0,
            catalog_item_ids=catalog, seed=args.seed, split_name="test",
        )
        ablations[dropped] = result.global_metrics["ndcg_at_k"]
        rows.append({"model": dropped, **result.global_metrics})

    metrics = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "metrics.csv", index=False)

    module_names = list(MODULE_FACTORIES)
    strongest = max(module_names, key=lambda name: per_user[name].mean())
    hybrid_values = per_user["hybrid_3tier"]
    strongest_values = per_user[strongest]
    delta, ci_low, ci_high = paired_bootstrap_delta(
        hybrid_values.tolist(), strongest_values.tolist(), n_boot=1000, seed=args.seed
    )
    p_values = []
    comparison_models = module_names + ["hybrid_uniform"]
    for name in comparison_models:
        other = per_user[name]
        joined = pd.concat([hybrid_values, other], axis=1, keys=["a", "b"]).dropna()
        from evaluation.stats import wilcoxon_p

        p_values.append(wilcoxon_p(joined["a"].tolist(), joined["b"].tolist()))
    adjusted = holm_bonferroni(p_values)

    cold_rows = coldstart_cohorts(hybrid, split, catalog, args.k, args.seed)
    pd.DataFrame(cold_rows).to_csv(args.out / "coldstart_cohorts.csv", index=False)

    lines = [
        "# Hybrid 3-tier Evaluation",
        "",
        f"- Split: leave_one_out, k={args.k}, seed={args.seed}",
        f"- Beta (tuned): cf={beta_payload['beta_cf']} seq={beta_payload['beta_seq']} cb={beta_payload['beta_cb']} "
        f"(val ndcg@10={beta_payload['val_ndcg@10']:.4f})",
        "",
        "## Test metrics",
        "",
        "| model | ndcg@10 | recall@10 | hit@10 | coverage |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['ndcg_at_k']:.4f} | {row['recall_at_k']:.4f} | "
            f"{row['hit_rate_at_k']:.4f} | {row['coverage']:.4f} |"
        )
    lines += [
        "",
        "## Ablation (read-only on test)",
        "",
        "| dropped | ndcg@10 |",
        "| --- | --- |",
    ]
    for name, value in ablations.items():
        lines.append(f"| {name} | {value:.4f} |")
    lines += [
        "",
        "## Significance vs strongest module",
        "",
        f"- Strongest module: `{strongest}`",
        f"- Hybrid vs strongest: delta={delta:.4f} [{ci_low:.4f}, {ci_high:.4f}]",
        "",
        "| comparison | p | p_holm |",
        "| --- | --- | --- |",
    ]
    for name, p_value, p_adjusted in zip(comparison_models, p_values, adjusted):
        lines.append(f"| hybrid vs {name} | {p_value:.4f} | {p_adjusted:.4f} |")
    lines += [
        "",
        "## Cold-start simulation",
        "",
        "See `coldstart_cohorts.csv` for per-root metrics by history cut.",
        "",
    ]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote hybrid evaluation to {args.out}")


if __name__ == "__main__":
    main()