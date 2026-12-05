from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from scripts.prepare_ml1m import main


def write_raw(tmp_path):
    data = tmp_path / "ml-1m"
    data.mkdir()
    (data / "ratings.dat").write_text(
        "1::10::5::100\n1::11::4::101\n2::10::3::102\n2::11::5::103\n",
        encoding="latin-1",
    )
    (data / "movies.dat").write_text(
        "10::Ten (1995)::Action|Drama\n11::Eleven (2000)::Comedy\n12::Unrated (2001)::Drama\n",
        encoding="latin-1",
    )
    (data / "users.dat").write_text(
        "1::F::1::0::10000\n2::M::25::2::20000\n", encoding="latin-1"
    )
    return data


def test_prepare_writes_static_movies_users_and_npz(tmp_path, monkeypatch):
    data = write_raw(tmp_path)
    processed = tmp_path / "processed"
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_ml1m.py",
            "--data-dir",
            str(data),
            "--processed-dir",
            str(processed),
            "--skip-download",
            "--genome-dir",
            str(tmp_path / "genome"),
        ],
    )
    main()

    movies = pd.read_csv(processed / "movies.csv")
    assert tuple(movies.columns) == ("item_id", "title", "year", "genres", "maturity")
    assert "avg_rating" not in movies.columns
    assert "vote_count" not in movies.columns
    assert (processed / "users.csv").exists()

    payload = np.load(processed / "item_features.npz", allow_pickle=False)
    assert {"matrix", "feature_names", "item_ids"} <= set(payload.files)
    manifest = json.loads((processed / "manifest.json").read_text())
    assert "processed_data_hash" in manifest
    assert "raw_sha256" in manifest
    assert (processed / "genome_coverage.json").exists()

    loaded = MovieLens1MLoader(data, processed_dir=processed).load()
    assert loaded.metadata["item_maturity"][10] == 0.1 or np.isnan(
        loaded.metadata["item_maturity"][10]
    )
    assert manifest["processed_data_hash"] == loaded.metadata["processed_data_hash"]
