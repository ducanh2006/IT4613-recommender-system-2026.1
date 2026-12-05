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

MOVIE_COLUMNS = ("item_id", "title", "year", "genres", "maturity")
MIN_GENOME_COVERAGE = 0.60


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate processed ML-1M data")
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    parser.add_argument("--min-genome-coverage", type=float, default=MIN_GENOME_COVERAGE)
    args = parser.parse_args(argv)

    processed = Path(args.processed_dir)
    if not (processed / "ratings.csv").exists():
        print("[SKIP] processed ML-1M data not available")
        return 2

    for name in ("ratings.csv", "movies.csv", "item_features.npz", "manifest.json"):
        if not (processed / name).exists():
            print(f"[FAIL] missing {processed / name}")
            return 1

    movies = pd.read_csv(processed / "movies.csv")
    if tuple(movies.columns) != MOVIE_COLUMNS:
        print(f"[FAIL] movies.csv columns {tuple(movies.columns)} != {MOVIE_COLUMNS}")
        return 1
    for forbidden in ("avg_rating", "vote_count"):
        if forbidden in movies.columns:
            print(f"[FAIL] movies.csv must not contain {forbidden}")
            return 1

    if not (processed / "users.csv").exists():
        print("[FAIL] users.csv is missing")
        return 1

    payload = np.load(processed / "item_features.npz", allow_pickle=False)
    for key in ("matrix", "feature_names", "item_ids"):
        if key not in payload:
            print(f"[FAIL] item_features.npz missing {key}")
            return 1
    if payload["matrix"].shape[0] != len(movies):
        print("[FAIL] item_features.npz row count does not match movies.csv")
        return 1

    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    loader = MovieLens1MLoader(
        experiment.REPO_ROOT / "data/ml-1m",
        processed_dir=processed,
    )
    dataset = loader.load()
    if manifest.get("processed_data_hash") != dataset.metadata.get("processed_data_hash"):
        print("[FAIL] manifest processed_data_hash does not match loaded dataset")
        return 1

    coverage_path = processed / "genome_coverage.json"
    if not coverage_path.exists():
        print("[FAIL] genome_coverage.json is missing")
        return 1
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    ratio = float(coverage.get("coverage_ratio", 0.0))
    if not coverage.get("n_covered"):
        print(f"[FAIL] genome coverage is zero ({ratio:.1%})")
        return 1
    if ratio < args.min_genome_coverage:
        print(
            f"[FAIL] genome coverage {ratio:.1%} < {args.min_genome_coverage:.1%}; "
            "the run is allowed but cannot be marked done-data"
        )
        return 1

    print(f"[PASS] processed data valid; genome coverage {ratio:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
