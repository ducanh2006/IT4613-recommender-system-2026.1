from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.recommender import experiment
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from backend.app.recommender.models.artifacts import (
    ArtifactMismatchError,
    idmap_hash,
    read_config,
    train_split_hash,
    validate_sidecar,
)
from evaluation.splits import build_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate hybrid artifact sidecars")
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    processed = experiment.PROCESSED_DIR
    if not (processed / "ratings.csv").exists():
        print("[SKIP] processed ML-1M data not available")
        return 2
    artifact_dir = Path(args.artifacts_dir)
    lightgcn = artifact_dir / "lightgcn.pt"
    sasrec = artifact_dir / "sasrec.pt"
    if not (lightgcn.exists() and sasrec.exists()):
        print("[SKIP] artifacts are not available yet")
        return 2

    dataset = MovieLens1MLoader(experiment.REPO_ROOT / "data/ml-1m", processed_dir=processed).load()
    split = build_split(dataset, **experiment.split_kwargs())
    expected = idmap_hash(split.train)
    for path in (lightgcn, sasrec):
        try:
            validate_sidecar(path, split.train, idmap_hash_value=expected, require_processed=False)
        except ArtifactMismatchError as exc:
            print(f"[FAIL] {exc}")
            return 1
    config_path = artifact_dir / "config.json"
    if config_path.exists():
        config = read_config(config_path)
        if config.get("train_split_hash") != train_split_hash(split.train):
            print("[FAIL] config.json train_split_hash does not match split.train")
            return 1
        if config.get("idmap_hashes", {}).get("lightgcn") != expected:
            print("[FAIL] config.json lightgcn idmap hash mismatch")
            return 1
    print("[PASS] artifact sidecars match split.train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
