from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.recommender import experiment
from backend.app.recommender.hybrid_service import HybridService
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from evaluation.splits import build_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the serving seam")
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    if not experiment.PROCESSED_RATINGS.exists():
        print("[SKIP] processed ML-1M data not available")
        return 2
    if not (Path(args.artifacts_dir) / "config.json").exists():
        print("[SKIP] artifacts are not available yet")
        return 2
    service = HybridService(
        data_dir=experiment.REPO_ROOT / "data/ml-1m",
        processed_dir=experiment.PROCESSED_DIR,
        artifacts_dir=Path(args.artifacts_dir),
    )
    items = service.recommend(user_id=1, top_k=5)
    if not items:
        print("[FAIL] HybridService returned no items")
        return 1
    required = {"id", "item_id", "title", "score", "predicted_score", "source"}
    if not all(required <= set(item) for item in items):
        print("[FAIL] HybridService payload shape is incomplete")
        return 1
    dataset = MovieLens1MLoader(
        experiment.REPO_ROOT / "data/ml-1m", processed_dir=experiment.PROCESSED_DIR
    ).load()
    split = build_split(dataset, **experiment.split_kwargs())
    seen = split.train.user_items().get(1, frozenset())
    if seen.intersection(item["id"] for item in items):
        print("[FAIL] HybridService leaked a seen item")
        return 1
    print("[PASS] HybridService smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
