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

import pandas as pd

from backend.app.recommender.features.tag_genome import (
    genome_coverage,
    load_genome,
    maturity_scores,
)
from backend.app.recommender.loaders.ml1m import MovieLens1MLoader

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
GENOME_BASE = "https://files.grouplens.org/datasets/movielens/ml-25m"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    digest.update(path.read_bytes())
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
        if not tags_path.exists():
            download(f"{GENOME_BASE}/genome-tags.csv", tags_path)
        if not scores_path.exists():
            download(f"{GENOME_BASE}/genome-scores.csv", scores_path)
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
    args = parser.parse_args()

    data_dir = ensure_ml1m(args.data_dir) if not args.skip_download else args.data_dir
    genome_paths = None if args.skip_download else ensure_genome(args.genome_dir)
    genome = load_genome(*genome_paths) if genome_paths else None

    loader = MovieLens1MLoader(data_dir, genome=genome)
    dataset = loader.load()

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    ratings = dataset.ratings.loc[:, ["user_id", "item_id", "rating", "timestamp"]]
    ratings.to_csv(args.processed_dir / "ratings.csv", index=False)

    titles = dataset.metadata.get("item_titles", {})
    years = dataset.metadata.get("release_years", {})
    genres = dataset.metadata.get("item_genres", {})
    maturity = dataset.metadata.get("item_maturity", {})
    counts = dataset.ratings.groupby("item_id").size()
    means = dataset.ratings.groupby("item_id")["rating"].mean()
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
            "avg_rating": [float(means.get(item_id, 0.0)) for item_id in dataset.id_map.item_ids],
            "vote_count": [int(counts.get(item_id, 0)) for item_id in dataset.id_map.item_ids],
        }
    )
    movies.to_csv(args.processed_dir / "movies.csv", index=False)

    features = dataset.item_features
    if features is not None:
        import numpy as np

        lookup = {item_id: idx for idx, item_id in enumerate(features.item_ids)}
        order = [lookup[item_id] for item_id in dataset.id_map.item_ids]
        matrix = features.matrix[order]
        np.savez_compressed(args.processed_dir / "item_features.npz", matrix=matrix)
        (args.processed_dir / "feature_names.json").write_text(
            json.dumps(list(features.feature_names)), encoding="utf-8"
        )

    manifest = {
        "dataset": dataset.name,
        "n_ratings": int(dataset.n_ratings),
        "n_users": int(dataset.n_users),
        "n_items": int(dataset.n_items),
        "zip_md5": md5_of(data_dir / "ml-1m.zip") if (data_dir / "ml-1m.zip").exists() else None,
        "has_genome": genome is not None,
    }
    (args.processed_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if genome is not None:
        coverage = genome_coverage(genome, list(dataset.id_map.item_ids), dataset.ratings)
        (args.processed_dir / "genome_coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"Genome coverage: {coverage['n_covered']}/{coverage['n_items']} items "
            f"({coverage['coverage_ratio']:.1%})"
        )

    print(f"Wrote processed dataset to {args.processed_dir}")


if __name__ == "__main__":
    main()