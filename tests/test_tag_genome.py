from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.recommender.features.tag_genome import (
    GenomeTable,
    load_genome,
    lsa_features,
    maturity_scores,
    tfidf_features,
)


def write_genome(tmp_path):
    tags = tmp_path / "genome-tags.csv"
    scores = tmp_path / "genome-scores.csv"
    tags.write_text("tagId,tag\n1,violence\n2,comedy\n3,romance\n", encoding="utf-8")
    scores.write_text(
        "movieId,tagId,relevance\n1,1,0.8\n1,2,0.1\n2,2,0.9\n2,3,0.4\n3,1,0.2\n",
        encoding="utf-8",
    )
    return scores, tags


def test_load_genome(tmp_path):
    scores, tags = write_genome(tmp_path)
    genome = load_genome(scores, tags)
    assert genome.tag_name(1) == "violence"
    assert genome.vector(1) == {1: 0.8, 2: 0.1}
    assert genome.has_genome(2)
    assert not genome.has_genome(999)


def test_maturity_scores_minmax_and_nan():
    genome = GenomeTable(
        tags={1: "violence", 2: "comedy"},
        scores={1: {1: 0.8}, 2: {1: 0.2}, 3: {2: 0.9}},
    )
    scores = maturity_scores(genome, [1, 2, 3])
    assert scores[1] == 1.0
    assert scores[2] == 0.0
    assert np.isnan(scores[3])


def test_tfidf_features_shape_and_normalization():
    movies = pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "title": ["A (1995)", "B (2000)", "C"],
            "genres": ["Action|Drama", "Comedy", "Action"],
        }
    )
    genome = GenomeTable(tags={1: "violence", 2: "comedy"}, scores={1: {1: 0.8}, 2: {2: 0.9}})
    features = tfidf_features(movies, genome)
    assert features.matrix.shape[0] == 3
    assert features.n_features == 19 + 2
    norms = np.linalg.norm(features.matrix, axis=1)
    assert np.allclose(norms, 1.0)
    assert "genre:Action" in features.feature_names
    assert "tag:violence" in features.feature_names


def test_tfidf_features_without_genome():
    movies = pd.DataFrame(
        {"item_id": [1, 2], "title": ["A (1995)", "B (2000)"], "genres": ["Action", "Comedy"]}
    )
    features = tfidf_features(movies, None)
    assert features.n_features == 19
    assert np.isfinite(features.matrix).all()


def test_lsa_features_reduces_dimensions():
    movies = pd.DataFrame(
        {
            "item_id": list(range(1, 11)),
            "title": [f"M{i} (2000)" for i in range(1, 11)],
            "genres": ["Action|Drama" if i % 2 else "Comedy" for i in range(1, 11)],
        }
    )
    features = tfidf_features(movies, None)
    reduced = lsa_features(features, n_components=4)
    assert reduced.matrix.shape[1] == 4
    norms = np.linalg.norm(reduced.matrix, axis=1)
    assert np.allclose(norms, 1.0)

def test_load_genome_filters_items(tmp_path):
    scores, tags = write_genome(tmp_path)
    genome = load_genome(scores, tags, item_ids=[1])
    assert genome.has_genome(1)
    assert not genome.has_genome(2)


def test_coverage_reports_missing_items(tmp_path):
    from backend.app.recommender.features.tag_genome import genome_coverage

    scores, tags = write_genome(tmp_path)
    genome = load_genome(scores, tags)
    ratings = pd.DataFrame(
        {"user_id": [1, 2, 3], "item_id": [1, 2, 99], "rating": [5.0, 4.0, 3.0]}
    )
    coverage = genome_coverage(genome, [1, 2, 99], ratings)
    assert coverage["n_items"] == 3
    assert coverage["n_covered"] == 2
    assert coverage["coverage_ratio"] == 2 / 3
    assert 99 in coverage["top_missing_item_ids"]
