from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from database.import_ml1m_catalog import (
    MARKER_KEY,
    _default_user_map,
    ensure_schema,
    main,
    normalize_title,
    parse_year,
    run_import,
)
from database import seed_data
from database.seed_data import has_import_marker

SCHEMA = Path("database/database.sql")


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.commit()
    return con


def _frames():
    movies = pd.DataFrame(
        [
            (1, "Godfather, The (1972)", "Crime|Drama"),
            (2, "Matrix, The (1999)", "Action|Sci-Fi"),
            (3, "Alien (1979)", "Horror|Sci-Fi"),
            (4, "Toy Story (1995)", "Animation|Children's"),
            (5, "Unknown Genre (2000)", "Drama|Bogus"),
            (6, "Third User (2001)", "Comedy"),
        ],
        columns=["item_id", "title", "genres"],
    )
    ratings = pd.DataFrame(
        [
            (1, 1, 5.0, 1000000000),
            (1, 2, 4.0, 1000000001),
            (1, 3, 4.5, 1000000002),
            (1, 4, 3.5, 1000000003),
            (1, 5, 5.0, 1000000004),
            (2, 1, 4.0, 1000000005),
            (2, 2, 5.0, 1000000006),
            (2, 3, 3.0, 1000000007),
            (2, 4, 4.0, 1000000008),
            (2, 6, 4.5, 1000000009),
        ],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    return movies, ratings


def _run(con, **kwargs):
    movies, ratings = _frames()
    return run_import(
        con,
        ratings=ratings,
        movies=movies,
        user_map={"alice_ml": 1, "bob_ml": 2},
        cold_username="charlie",
        movie_count=3,
        **kwargs,
    )


def test_title_normalization_and_year():
    assert normalize_title("Godfather, The (1972)") == "The Godfather"
    assert normalize_title("Shawshank Redemption, The (1994)") == "The Shawshank Redemption"
    assert normalize_title("Matrix, The (1999)") == "The Matrix"
    assert normalize_title("Alien (1979)") == "Alien"
    assert parse_year("Godfather, The (1972)") == 1972


def test_core_import_and_timestamp_text():
    con = _db()
    report = _run(con)
    assert report.n_movies >= 3
    assert con.execute("SELECT COUNT(*) FROM movies WHERE ml_movie_id IS NOT NULL").fetchone()[0] == report.n_movies
    assert con.execute("SELECT COUNT(*) FROM users WHERE ml_user_id IS NOT NULL").fetchone()[0] == 2
    assert con.execute("SELECT COUNT(*) FROM users WHERE username='charlie'").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM ratings WHERE source='ml1m_import'").fetchone()[0] > 0
    assert con.execute("SELECT COUNT(*) FROM ratings WHERE typeof(timestamp) != 'text'").fetchone()[0] == 0
    assert has_import_marker(con)
    marker = json.loads(con.execute("SELECT value FROM import_state WHERE key=?", (MARKER_KEY,)).fetchone()[0])
    assert marker["version"] == 1
    assert marker["n_movies"] == report.n_movies
    assert "updated_at" in marker


def test_unknown_genre_is_skipped():
    con = _db()
    report = _run(con)
    assert report.skipped_unknown_genres == 1
    assert con.execute("SELECT COUNT(*) FROM movies WHERE title='Unknown Genre'").fetchone()[0] == 1


def test_second_import_preserves_ui_rating_and_seed_rows_removed():
    con = _db()
    _run(con)
    user_id = con.execute("SELECT id FROM users WHERE username='alice_ml'").fetchone()[0]
    movie_id = con.execute("SELECT id FROM movies WHERE ml_movie_id=1").fetchone()[0]
    con.execute(
        "UPDATE ratings SET rating=5.0, timestamp='2026-01-01 00:00:00', source='ui' "
        "WHERE user_id=? AND movie_id=?",
        (user_id, movie_id),
    )
    con.execute(
        "UPDATE ratings SET rating=4.0, timestamp='2026-01-01 00:00:00', source='seed_demo' "
        "WHERE user_id=? AND movie_id=?",
        (user_id, con.execute("SELECT id FROM movies WHERE ml_movie_id=2").fetchone()[0]),
    )
    con.commit()
    report = _run(con)
    ui = con.execute(
        "SELECT rating, source FROM ratings WHERE user_id=? AND movie_id=?",
        (user_id, movie_id),
    ).fetchone()
    assert tuple(ui) == (5.0, "ui")
    assert con.execute(
        "SELECT COUNT(*) FROM ratings WHERE user_id=? AND source='seed_demo'", (user_id,)
    ).fetchone()[0] == 0
    assert report.n_ratings > 0


def test_dry_run_does_not_write_data():
    con = _db()
    _run(con)
    before = {
        "ratings": con.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
        "movies": con.execute("SELECT COUNT(*) FROM movies").fetchone()[0],
        "users": con.execute("SELECT COUNT(*) FROM users").fetchone()[0],
    }
    report = _run(con, dry_run=True)
    after = {
        "ratings": con.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
        "movies": con.execute("SELECT COUNT(*) FROM movies").fetchone()[0],
        "users": con.execute("SELECT COUNT(*) FROM users").fetchone()[0],
    }
    assert before == after
    assert report.dry_run


def test_preserves_real_poster_and_overview_on_upsert():
    con = _db()
    con.execute(
        "INSERT INTO movies(id,title,overview,poster_url,ml_movie_id) "
        "VALUES(100001,'Old','Real overview','https://real/poster.jpg',1)"
    )
    con.commit()
    _run(con)
    row = con.execute(
        "SELECT title, overview, poster_url FROM movies WHERE ml_movie_id=1"
    ).fetchone()
    assert row[1] == "Real overview"
    assert row[2] == "https://real/poster.jpg"
    assert row[0] == "The Godfather"


def test_duplicate_ml_movie_id_raises_clear_error():
    con = _db()
    con.execute("INSERT INTO movies(id,title,ml_movie_id) VALUES(1,'a',7)")
    con.execute("INSERT INTO movies(id,title,ml_movie_id) VALUES(2,'b',7)")
    with pytest.raises(ImportError, match="duplicate movies.ml_movie_id"):
        ensure_schema(con)


def test_cli_rejects_mapped_users_not_nine():
    with pytest.raises(SystemExit):
        main(["--mapped-users", "1"])


def test_seed_guard_handles_missing_table():
    con = sqlite3.connect(":memory:")
    assert has_import_marker(con) is False
    con.execute("CREATE TABLE import_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("INSERT INTO import_state VALUES('ml1m_catalog_v1','{}')")
    assert has_import_marker(con) is True


def test_seed_data_guard_keeps_imported_stats(tmp_path):
    con = _db()
    _run(con)
    db_path = tmp_path / "app.db"
    dst = sqlite3.connect(db_path)
    con.backup(dst)
    dst.close()
    con.close()

    previous_db = seed_data.DB_FILE
    seed_data.DB_FILE = str(db_path)
    try:
        before = sqlite3.connect(db_path)
        stats = before.execute(
            "SELECT id, rating_avg, vote_count FROM movies WHERE ml_movie_id IS NOT NULL ORDER BY id"
        ).fetchall()
        before.close()

        seed_data.init_database()

        after = sqlite3.connect(db_path)
        assert after.execute("SELECT id, rating_avg, vote_count FROM movies WHERE ml_movie_id IS NOT NULL ORDER BY id").fetchall() == stats
        assert after.execute("SELECT COUNT(*) FROM ratings WHERE source='seed_demo'").fetchone()[0] == 0
        after.close()
    finally:
        seed_data.DB_FILE = previous_db


def test_default_user_map_matches_personas():
    mapping = _default_user_map()
    assert mapping["alice"] == 4085
    assert mapping["bob"] == 1926
    assert mapping["dave"] == 195
    assert len(mapping) == 9
    assert len(set(mapping.values())) == 9
