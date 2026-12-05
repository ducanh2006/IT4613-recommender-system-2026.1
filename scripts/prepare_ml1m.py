from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender.features.tag_genome import (
    genome_coverage,
    load_genome,
    lsa_features,
)
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML25M_ZIP_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
GENOME_FILES = ("genome-tags.csv", "genome-scores.csv")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)


def ensure_ml1m(data_dir: Path) -> Path:
    ratings = data_dir / "ratings.dat"
    if ratings.exists():
        return data_dir
    zip_path = data_dir / "ml-1m.zip"
    if not zip_path.exists():
        download(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)
    extracted = data_dir / "ml-1m"
    if extracted.exists() and not ratings.exists():
        for name in ("ratings.dat", "movies.dat", "users.dat"):
            source = extracted / name
            if source.exists():
                source.replace(data_dir / name)
    return data_dir


def ensure_genome(genome_dir: Path) -> tuple[Path, Path] | None:
    tags_path = genome_dir / "genome-tags.csv"
    scores_path = genome_dir / "genome-scores.csv"
    if tags_path.exists() and scores_path.exists():
        return scores_path, tags_path
    try:
        zip_path = genome_dir / "ml-25m.zip"
        if not zip_path.exists():
            download(ML25M_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            for name in GENOME_FILES:
                member = f"ml-25m/{name}"
                if member not in archive.namelist():
                    raise FileNotFoundError(f"{member} missing from {zip_path}")
                (genome_dir / name).write_bytes(archive.read(member))
    except Exception as exc:  # noqa: BLE001
        print(f"Genome download failed ({exc}); continuing without genome.")
        return None
    return scores_path, tags_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MovieLens-1M for the hybrid stack")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/ml-1m"))
    parser.add_argument("--genome-dir", type=Path, default=Path("data/ml-25m"))
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--content-features", choices=("tfidf", "lsa"), default="tfidf")
    args = parser.parse_args()

    data_dir = ensure_ml1m(args.data_dir) if not args.skip_download else args.data_dir
    if not (data_dir / "ratings.dat").exists():
        raise SystemExit(f"ratings.dat not found in {data_dir}")

    ratings_preview = MovieLens1MLoader._read_ratings(data_dir / "ratings.dat")
    ml1m_item_ids = sorted(int(value) for value in ratings_preview["item_id"].unique())

    genome = None
    if args.skip_download:
        scores = args.genome_dir / "genome-scores.csv"
        tags = args.genome_dir / "genome-tags.csv"
        genome_paths = (scores, tags) if scores.exists() and tags.exists() else None
    else:
        genome_paths = ensure_genome(args.genome_dir)
    if genome_paths is not None:
        genome = load_genome(*genome_paths, item_ids=ml1m_item_ids)

    loader = MovieLens1MLoader(data_dir, genome=genome)
    dataset = loader.load()

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    dataset.ratings.loc[:, ["user_id", "item_id", "rating", "timestamp"]].to_csv(
        args.processed_dir / "ratings.csv", index=False
    )

    titles = dataset.metadata.get("item_titles", {})
    years = dataset.metadata.get("release_years", {})
    genres = dataset.metadata.get("item_genres", {})
    maturity = dataset.metadata.get("item_maturity", {})
    movies = pd.DataFrame(
        {
            "item_id": list(dataset.id_map.item_ids),
            "title": [titles.get(item_id, str(item_id)) for item_id in dataset.id_map.item_ids],
            "year": [years.get(item_id) for item_id in dataset.id_map.item_ids],
            "genres": [
                "|".join(sorted(genres.get(item_id, frozenset())))
                for item_id in dataset.id_map.item_ids
            ],
            "maturity": [maturity.get(item_id) for item_id in dataset.id_map.item_ids],
        }
    )
    movies.to_csv(args.processed_dir / "movies.csv", index=False)

    users = loader.read_users()
    if not users.empty:
        users.loc[:, ["user_id", "gender", "age", "occupation", "zip"]].to_csv(
            args.processed_dir / "users.csv", index=False
        )

    features = dataset.item_features
    if features is not None:
        if args.content_features == "lsa":
            features = lsa_features(features, n_components=128, seed=42)
        lookup = {item_id: idx for idx, item_id in enumerate(features.item_ids)}
        order = [lookup[item_id] for item_id in dataset.id_map.item_ids]
        matrix = features.matrix[order]
        np.savez_compressed(
            args.processed_dir / "item_features.npz",
            matrix=matrix,
            feature_names=np.asarray(features.feature_names, dtype=str),
            item_ids=np.asarray(list(dataset.id_map.item_ids), dtype=np.int64),
        )
        (args.processed_dir / "feature_names.json").write_text(
            json.dumps(list(features.feature_names)), encoding="utf-8"
        )
        processed_hash = None
    else:
        processed_hash = None

    # Compute the fingerprint from the files a later loader will actually read.
    # This makes prepare/load hash equality structural instead of relying on
    # two in-memory views happening to serialize identically.
    saved_dataset = MovieLens1MLoader(args.data_dir, processed_dir=args.processed_dir).load()
    processed_hash = saved_dataset.metadata["processed_data_hash"]

    raw_hashes = {
        name: sha256_of(data_dir / name)
        for name in ("ratings.dat", "movies.dat", "users.dat")
        if (data_dir / name).exists()
    }
    manifest = {
        "dataset": dataset.name,
        "content_features": args.content_features,
        "n_ratings": int(dataset.n_ratings),
        "n_users": int(dataset.n_users),
        "n_items": int(dataset.n_items),
        "has_genome": genome is not None,
        "raw_sha256": raw_hashes,
        "processed_data_hash": processed_hash,
    }
    (args.processed_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    item_ids = list(dataset.id_map.item_ids)
    if genome is not None:
        coverage = genome_coverage(genome, item_ids, dataset.ratings)
    else:
        coverage = {
            "n_items": len(item_ids),
            "n_covered": 0,
            "coverage_ratio": 0.0,
            "n_ratings": int(len(dataset.ratings)),
            "n_ratings_covered": 0,
            "ratings_coverage_ratio": 0.0,
            "top_missing_item_ids": [],
            "note": "genome unavailable; maturity is NaN and max_maturity fails closed",
        }
    (args.processed_dir / "genome_coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Wrote {dataset.n_ratings} ratings, {dataset.n_users} users, "
        f"{dataset.n_items} items to {args.processed_dir}"
    )
    print(
        f"Genome coverage: {coverage['n_covered']}/{coverage['n_items']} items "
        f"({coverage['coverage_ratio']:.1%})"
    )


if __name__ == "__main__":
    main()
