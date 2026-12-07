"""Segment the hybrid evaluation per-user metrics.

Reads ``results/hybrid/per_user_metrics.csv`` (written by
``scripts/run_hybrid_eval.py``) and produces nDCG/Recall by user segment:

* ``n_train`` bucket: 0, 1-4, 5-20, 21+
* dominant genre of the user (from highly rated training items)

For every rerank variant it also reports the paired delta against
``hybrid_3tier`` and ``sasrec`` with a bootstrap CI, so a segment-level
regression cannot hide behind the global average.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender import experiment
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from evaluation.splits import build_split
from evaluation.stats import paired_bootstrap_delta

BUCKET_LABELS = ("0", "1-4", "5-20", "21+")
RERANK_MODELS = (
    "hybrid_3tier_rerank",
    "hybrid_3tier_rerank_capped",
    "rerank_no_cf",
    "rerank_no_cb",
    "rerank_no_kb",
    "rerank_no_metadata",
)


def _n_train_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count <= 4:
        return "1-4"
    if count <= 20:
        return "5-20"
    return "21+"


def _dominant_genres(ratings: pd.DataFrame, genres_by_item: dict) -> pd.Series:
    high = ratings[ratings["rating"] >= 4.0][["user_id", "item_id"]].copy()
    high["genre"] = high["item_id"].map(lambda item: tuple(genres_by_item.get(item, ())))
    high = high.explode("genre").dropna(subset=["genre"])
    if high.empty:
        return pd.Series(dtype=object)
    counts = high.groupby(["user_id", "genre"]).size()
    return counts.groupby(level=0).idxmax().map(lambda pair: pair[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-segment hybrid report")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument(
        "--per-user",
        type=Path,
        default=experiment.HYBRID_RESULTS_DIR / "per_user_metrics.csv",
    )
    parser.add_argument(
        "--out", type=Path, default=experiment.HYBRID_RESULTS_DIR / "segment_report.md"
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    per_user = pd.read_csv(args.per_user)
    loader = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir)
    dataset = loader.load()
    split = build_split(dataset, **experiment.split_kwargs())

    train = split.train.ratings
    counts = train.groupby("user_id").size()
    genres_by_item = dataset.metadata.get("item_genres", {})
    dominant = _dominant_genres(train, genres_by_item)

    per_user = per_user.copy()
    per_user["n_train_bucket"] = (
        per_user["user_id"].map(lambda user: int(counts.get(user, 0))).map(_n_train_bucket)
    )
    per_user["dominant_genre"] = per_user["user_id"].map(
        lambda user: dominant.get(user, "unknown")
    )

    lines = ["# Segment report", ""]
    lines += [
        "Segments: `n_train` bucket and the user's dominant genre.",
        "Deltas use a paired bootstrap 95% CI against `hybrid_3tier` and `sasrec`.",
        "",
    ]
    for segment in ("n_train_bucket", "dominant_genre"):
        lines += [f"## by {segment}", ""]
        table = (
            per_user.groupby(["model", segment])[["ndcg_at_k", "recall_at_k"]]
            .mean()
            .reset_index()
        )
        pivot = table.pivot(index="model", columns=segment, values="ndcg_at_k")
        pivot = pivot.reindex([name for name in per_user["model"].unique()])
        lines.append("### nDCG@10")
        lines.append("")
        lines.append("| model | " + " | ".join(str(c) for c in pivot.columns) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in pivot.columns) + " |")
        for model, row in pivot.iterrows():
            values = " | ".join(
                f"{value:.4f}" if pd.notna(value) else "-" for value in row
            )
            lines.append(f"| {model} | {values} |")
        lines.append("")

        for baseline in ("hybrid_3tier", "sasrec"):
            lines += [f"### delta vs {baseline} (nDCG@10, CI)", ""]
            lines.append("| model | segment | delta | ci_low | ci_high | n_users |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for model in RERANK_MODELS:
                if model not in set(per_user["model"]):
                    continue
                for value in pivot.columns:
                    frame = per_user[per_user[segment] == value]
                    a = frame[frame["model"] == model].set_index("user_id")["ndcg_at_k"]
                    b = frame[frame["model"] == baseline].set_index("user_id")["ndcg_at_k"]
                    joined = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
                    if joined.empty:
                        continue
                    delta, low, high = paired_bootstrap_delta(
                        joined["a"].tolist(),
                        joined["b"].tolist(),
                        n_boot=args.n_boot,
                        seed=args.seed,
                    )
                    lines.append(
                        f"| {model} | {value} | {delta:.4f} | {low:.4f} | "
                        f"{high:.4f} | {len(joined)} |"
                    )
            lines.append("")

    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
