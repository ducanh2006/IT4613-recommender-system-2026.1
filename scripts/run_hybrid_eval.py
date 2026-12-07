from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backend.app.recommender import experiment
from backend.app.recommender.hybrid.three_tier import HybridRecommender
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from backend.app.recommender.models import (
    ContentBasedRecommender,
    ItemKNNRecommender,
    KnowledgeBasedRecommender,
    LightGCNRecommender,
    PopularityRecommender,
    SASRecRecommender,
)
from backend.app.recommender.models.artifacts import read_config
from evaluation.hybrid_report import (
    METRICS_COLUMNS,
    METRICS_ROWS,
    build_hybrid_report,
    write_run_manifest,
)
from evaluation.metrics import evaluate_ranking
from evaluation.runner import compute_diversity_novelty
from evaluation.splits import build_split
from evaluation.stats import holm_bonferroni, paired_bootstrap_delta, wilcoxon_p
from scripts.coldstart import evaluate_cold_cohort

ABLATIONS = {
    "no_cf": lambda beta: (0.0, beta[1], beta[2]),
    "no_seq": lambda beta: (beta[0], 0.0, beta[2]),
    "no_cb": lambda beta: (beta[0], beta[1], 0.0),
}


def _evaluate(model, split, catalog, k, seed, run_id, *, fit=True, load_only=False, label=None):
    if fit:
        if load_only:
            model.fit(split.train, split.validation, load_only=True)
        else:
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
    diversity, novelty = compute_diversity_novelty(
        result.samples, split.train, split.train.item_features
    )
    metrics = result.global_metrics
    row = {
        "model": label or model.name,
        "ndcg@10": metrics.get("ndcg_at_k", float("nan")),
        "recall@10": metrics.get("recall_at_k", float("nan")),
        "hit@10": metrics.get("hit_rate_at_k", float("nan")),
        "coverage": metrics.get("coverage", float("nan")),
        "diversity": diversity,
        "novelty": novelty,
        "n_users": metrics.get("n_users", 0.0),
        "run_id": run_id,
    }
    return result, row


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the 3-tier hybrid on the test split")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument("--out", type=Path, default=experiment.HYBRID_RESULTS_DIR)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-coldstart", action="store_true")
    parser.add_argument("--cold-ks", default="0,1,3,4")
    parser.add_argument("--cold-epochs", type=int, default=15)
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    config_path = artifacts_dir / "config.json"
    beta_path = artifacts_dir / "beta.json"
    if not config_path.exists() or not beta_path.exists():
        raise SystemExit("artifacts/config.json or beta.json missing; run scripts/tune_beta.py first")
    config = read_config(config_path)
    beta_payload = json.loads(beta_path.read_text(encoding="utf-8"))
    run_id = config.get("run_id")
    if not run_id or beta_payload.get("run_id") != run_id:
        raise SystemExit("run_id mismatch between config.json and beta.json")
    tuned = (
        float(beta_payload["beta_cf"]),
        float(beta_payload["beta_seq"]),
        float(beta_payload["beta_cb"]),
    )

    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, **experiment.split_kwargs())
    catalog = tuple(sorted(split.train.items, key=str))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in (out_dir / "run_manifest.json",):
        stale.unlink(missing_ok=True)

    results: dict[str, object] = {}
    rows: list[dict] = []
    per_user: dict[str, pd.Series] = {}

    base_factories = {
        "popularity": lambda: PopularityRecommender(),
        "item_knn": lambda: ItemKNNRecommender(),
        "content_based": lambda: ContentBasedRecommender(),
        "knowledge_based": lambda: KnowledgeBasedRecommender(),
        "lightgcn": lambda: LightGCNRecommender(
            seed=args.seed, artifact_path=artifacts_dir / "lightgcn.pt"
        ),
        "sasrec": lambda: SASRecRecommender(
            seed=args.seed, artifact_path=artifacts_dir / "sasrec.pt"
        ),
    }
    for name, factory in base_factories.items():
        model = factory()
        load_only = name in {"lightgcn", "sasrec"}
        result, row = _evaluate(
            model, split, catalog, args.k, args.seed, run_id, load_only=load_only
        )
        results[name] = result
        rows.append(row)
        per_user[name] = result.per_user.set_index("user_id")["ndcg_at_k"]

    hybrid = HybridRecommender(
        beta=tuned,
        seed=args.seed,
        artifacts_dir=artifacts_dir,
        max_candidates=None,
    )
    hybrid_result, hybrid_row = _evaluate(
        hybrid, split, catalog, args.k, args.seed, run_id, load_only=True
    )
    results["hybrid_3tier"] = hybrid_result
    rows.append(hybrid_row)
    per_user["hybrid_3tier"] = hybrid_result.per_user.set_index("user_id")["ndcg_at_k"]

    uniform = HybridRecommender(
        beta=(1 / 3, 1 / 3, 1 / 3),
        seed=args.seed,
        artifacts_dir=artifacts_dir,
        max_candidates=None,
    )
    uniform_result, uniform_row = _evaluate(
        uniform, split, catalog, args.k, args.seed, run_id, load_only=True, label="hybrid_uniform"
    )
    results["hybrid_uniform"] = uniform_result
    rows.append(uniform_row)
    per_user["hybrid_uniform"] = uniform_result.per_user.set_index("user_id")["ndcg_at_k"]

    capped = HybridRecommender(
        beta=tuned,
        seed=args.seed,
        artifacts_dir=artifacts_dir,
        max_candidates=2000,
    )
    capped_result, capped_row = _evaluate(
        capped, split, catalog, args.k, args.seed, run_id, load_only=True, label="hybrid_capped_2000"
    )
    results["hybrid_capped_2000"] = capped_result
    rows.append(capped_row)
    per_user["hybrid_capped_2000"] = capped_result.per_user.set_index("user_id")["ndcg_at_k"]

    for name, transform in ABLATIONS.items():
        model = HybridRecommender(
            beta=transform(tuned),
            seed=args.seed,
            artifacts_dir=artifacts_dir,
            max_candidates=None,
        )
        result, row = _evaluate(
            model, split, catalog, args.k, args.seed, run_id, load_only=True, label=name
        )
        results[name] = result
        rows.append(row)

    reranker_path = artifacts_dir / "reranker.txt"
    if not reranker_path.exists():
        raise SystemExit("reranker.txt missing; run scripts/train_reranker.py first")
    rerank_variants = {
        "hybrid_3tier_rerank": {"max_candidates": None, "rerank_drop_groups": ()},
        "hybrid_3tier_rerank_capped": {
            "max_candidates": 2000,
            "rerank_drop_groups": (),
        },
        "rerank_no_cf": {"max_candidates": None, "rerank_drop_groups": ("cf",)},
        "rerank_no_cb": {"max_candidates": None, "rerank_drop_groups": ("cb",)},
        "rerank_no_kb": {"max_candidates": None, "rerank_drop_groups": ("kb",)},
        "rerank_no_metadata": {
            "max_candidates": None,
            "rerank_drop_groups": ("metadata",),
        },
    }
    for name, options in rerank_variants.items():
        model = HybridRecommender(
            beta=tuned,
            seed=args.seed,
            artifacts_dir=artifacts_dir,
            reranker_path=reranker_path,
            **options,
        )
        result, row = _evaluate(
            model,
            split,
            catalog,
            args.k,
            args.seed,
            run_id,
            load_only=True,
            label=name,
        )
        results[name] = result
        rows.append(row)
        per_user[name] = result.per_user.set_index("user_id")["ndcg_at_k"]

    metrics = pd.DataFrame(rows)
    metrics = metrics.loc[:, METRICS_COLUMNS]
    if set(metrics["model"]) != set(METRICS_ROWS):
        raise SystemExit("metrics rows do not match the expected model set")
    metrics.to_csv(out_dir / "metrics.csv", index=False)

    per_user_frames = []
    for label, result in results.items():
        frame = result.per_user.copy()
        frame["model"] = label
        per_user_frames.append(frame)
    if per_user_frames:
        pd.concat(per_user_frames, ignore_index=True).to_csv(
            out_dir / "per_user_metrics.csv", index=False
        )

    base_models = [name for name in base_factories]
    strongest = max(base_models, key=lambda name: per_user[name].mean())
    hybrid_values = per_user["hybrid_3tier"]
    strongest_values = per_user[strongest]
    delta, ci_low, ci_high = paired_bootstrap_delta(
        hybrid_values.tolist(), strongest_values.tolist(), n_boot=1000, seed=args.seed
    )
    comparison_names = [strongest, "hybrid_uniform"]
    raw_pvalues = []
    for name in comparison_names:
        joined = pd.concat(
            [hybrid_values, per_user[name]], axis=1, keys=["a", "b"]
        ).dropna()
        raw_pvalues.append(wilcoxon_p(joined["a"].tolist(), joined["b"].tolist()))
    adjusted = holm_bonferroni(raw_pvalues)
    p_values = {
        name: (raw_pvalues[index], adjusted[index])
        for index, name in enumerate(comparison_names)
    }

    extra_significance = []
    rerank_pairs = [
        ("hybrid_3tier_rerank", strongest),
        ("hybrid_3tier_rerank_capped", strongest),
        ("hybrid_3tier_rerank", "hybrid_3tier"),
    ]
    raw_extra = []
    joined_extra = []
    for name, baseline_name in rerank_pairs:
        values = per_user[name]
        baseline_values = per_user[baseline_name]
        delta_extra, low_extra, high_extra = paired_bootstrap_delta(
            values.tolist(), baseline_values.tolist(), n_boot=1000, seed=args.seed
        )
        joined = pd.concat(
            [values, baseline_values], axis=1, keys=["a", "b"]
        ).dropna()
        raw_extra.append(wilcoxon_p(joined["a"].tolist(), joined["b"].tolist()))
        joined_extra.append(
            {
                "model": name,
                "baseline": baseline_name,
                "delta": delta_extra,
                "ci_low": low_extra,
                "ci_high": high_extra,
            }
        )
    adjusted_extra = holm_bonferroni(raw_extra)
    for entry, p_raw, p_adj in zip(joined_extra, raw_extra, adjusted_extra):
        entry["p_raw"] = p_raw
        entry["p_holm"] = p_adj
        extra_significance.append(entry)

    beta_grid_tuning = experiment.BETA_GRID_TUNING
    if beta_grid_tuning.exists():
        beta_grid = pd.read_csv(beta_grid_tuning)
        beta_grid.to_csv(out_dir / "beta_grid.csv", index=False)
    else:
        beta_grid = pd.DataFrame()

    cold_frame = None
    if not args.skip_coldstart:
        cold_frame = evaluate_cold_cohort(
            dataset,
            split,
            artifacts_dir=artifacts_dir,
            cold_ks=tuple(int(value) for value in args.cold_ks.split(",") if value.strip()),
            cold_epochs=args.cold_epochs,
            seed=args.seed,
            run_id=run_id,
        )
        cold_frame.to_csv(out_dir / "coldstart_cohorts.csv", index=False)
    else:
        (out_dir / "coldstart_cohorts.csv").unlink(missing_ok=True)

    report = build_hybrid_report(
        metrics,
        beta_payload=beta_payload,
        strongest=strongest,
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_values=p_values,
        coldstart=cold_frame,
        run_id=run_id,
        extra_significance=extra_significance,
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")

    run_config = dict(config)
    run_config.update(
        {
            "run_id": run_id,
            "evaluated": True,
            "metrics_file": str(out_dir / "metrics.csv"),
            "report_file": str(out_dir / "report.md"),
            "coldstart_skipped": bool(args.skip_coldstart),
            "beta_grid_file": str(out_dir / "beta_grid.csv") if not beta_grid.empty else None,
        }
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_run_manifest(
        out_dir / "run_manifest.json",
        artifacts_dir=artifacts_dir,
        results_dir=out_dir,
        run_id=run_id,
        config=run_config,
        extra_files=(experiment.BETA_GRID_TUNING,),
    )
    print(f"Wrote hybrid evaluation to {out_dir} (run={run_id})")


if __name__ == "__main__":
    main()
