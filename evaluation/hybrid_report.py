"""Markdown report and run-manifest helpers for the hybrid evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from backend.app.recommender.hashing import hash_file

METRICS_ROWS = (
    "popularity",
    "item_knn",
    "content_based",
    "knowledge_based",
    "lightgcn",
    "sasrec",
    "hybrid_3tier",
    "hybrid_uniform",
    "hybrid_capped_2000",
    "no_cf",
    "no_seq",
    "no_cb",
    "hybrid_3tier_rerank",
    "hybrid_3tier_rerank_capped",
    "rerank_no_cf",
    "rerank_no_cb",
    "rerank_no_kb",
    "rerank_no_metadata",
)
METRICS_COLUMNS = (
    "model",
    "ndcg@10",
    "recall@10",
    "hit@10",
    "coverage",
    "diversity",
    "novelty",
    "n_users",
    "run_id",
)
REPORT_SECTIONS = (
    "metadata",
    "test_metrics",
    "significance",
    "beta_grid",
    "diversity_novelty",
    "cold_start",
)


def write_run_manifest(
    path: Path,
    *,
    artifacts_dir: Path,
    results_dir: Path,
    run_id: str,
    config: Mapping[str, Any],
    extra_files: Sequence[Path] = (),
) -> dict[str, Any]:
    files: dict[str, str] = {}
    target = path.resolve()
    for directory in (artifacts_dir, results_dir):
        if not directory.exists():
            continue
        for file in sorted(directory.rglob("*")):
            if file.is_file() and file.resolve() != target:
                files[str(file)] = hash_file(file)
    for file in extra_files:
        if file.exists() and file.resolve() != target:
            files[str(file)] = hash_file(file)
    payload = {
        "run_id": run_id,
        "git_commit": config.get("git_commit"),
        "processed_data_hash": config.get("processed_data_hash"),
        "train_split_hash": config.get("train_split_hash"),
        "scopes_hash": config.get("scopes_hash"),
        "files": files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def build_hybrid_report(
    metrics: pd.DataFrame,
    *,
    beta_payload: Mapping[str, Any],
    strongest: str,
    delta: float,
    ci_low: float,
    ci_high: float,
    p_values: Mapping[str, tuple[float, float]],
    coldstart: pd.DataFrame | None,
    run_id: str,
    extra_significance: Sequence[Mapping[str, Any]] = (),
) -> str:
    lines = ["# Hybrid 3-tier Evaluation", ""]
    lines += ["## metadata", ""]
    lines += [
        f"- run_id: `{run_id}`",
        f"- split: leave_one_out, k=10",
        f"- beta: cf={beta_payload.get('beta_cf')} seq={beta_payload.get('beta_seq')} "
        f"cb={beta_payload.get('beta_cb')} (val_ndcg@10={beta_payload.get('val_ndcg@10')})",
        f"- strongest base: `{strongest}`",
        "",
    ]

    lines += ["## test_metrics", ""]
    lines += ["| model | ndcg@10 | recall@10 | hit@10 | coverage | diversity | novelty |"]
    lines += ["| --- | --- | --- | --- | --- | --- | --- |"]
    for _, row in metrics.iterrows():
        lines.append(
            f"| {row['model']} | {row['ndcg@10']:.4f} | {row['recall@10']:.4f} | "
            f"{row['hit@10']:.4f} | {row['coverage']:.4f} | {row['diversity']:.4f} | "
            f"{row['novelty']:.4f} |"
        )
    lines.append("")

    lines += ["## significance", ""]
    lines += [
        f"- hybrid vs strongest: delta={delta:.4f} [{ci_low:.4f}, {ci_high:.4f}]",
        "",
        "| comparison | p | p_holm |",
        "| --- | --- | --- |",
    ]
    for name, (p_raw, p_adj) in p_values.items():
        lines.append(f"| hybrid vs {name} | {p_raw:.4f} | {p_adj:.4f} |")
    for entry in extra_significance:
        lines.append(
            f"- {entry['model']} vs {entry['baseline']}: "
            f"delta={entry['delta']:.4f} [{entry['ci_low']:.4f}, {entry['ci_high']:.4f}]"
        )
        lines.append(
            f"| {entry['model']} vs {entry['baseline']} | "
            f"{entry['p_raw']:.4f} | {entry['p_holm']:.4f} |"
        )
    lines.append("")

    lines += ["## beta_grid", ""]
    lines += [
        "Full grid: `results/tuning/beta_grid.csv` (66 rows).",
        "",
    ]

    lines += ["## diversity_novelty", ""]
    lines += [
        "Diversity and novelty are computed from each model's recommendation samples "
        "and the training split.",
        "",
    ]

    lines += ["## cold_start", ""]
    if coldstart is None or coldstart.empty:
        lines += ["Cold-start was skipped for this run.", ""]
    else:
        lines += [
            "Simulated cohort (k < threshold), 5 base models + hybrid.",
            "`hybrid_vs_best_base_*` measures the hybrid cold/sparse path against the best",
            "base module; it is not a measure of the Tier-3 blend quality.",
            "`routing_branch_hit_rate` uses knowledge_based/content_based as a proxy for the",
            "selected branch. SASRec cold-start is an approximation (input sequence cut only).",
            "",
        ]
        lines += ["| k | model | ndcg@10 | hit@10 | path |"]
        lines += ["| --- | --- | --- | --- | --- |"]
        for _, row in coldstart.iterrows():
            lines.append(
                f"| {row['k_history']} | {row['model']} | {row['ndcg@10']:.4f} | "
                f"{row['hit@10']:.4f} | {row['path']} |"
            )
        lines.append("")
    return "\n".join(lines)
