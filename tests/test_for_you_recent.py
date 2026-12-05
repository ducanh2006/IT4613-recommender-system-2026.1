from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.app.api.recommendations import _prioritize_recent

SCHEMA = Path("database/database.sql")


def _db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO genres(id,name) VALUES(1,'Hành Động')")
    for movie_id, year in [(1, 1999), (2, 2000), (3, 2020), (4, 2023), (5, 2021)]:
        con.execute(
            "INSERT INTO movies(id,title,release_year,rating_avg,vote_count) VALUES(?,?,?,?,?)",
            (movie_id, f"Movie {movie_id}", year, 4.0, 10),
        )
        con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(?,1)", (movie_id,))
    con.execute("INSERT INTO users(id,username) VALUES(1,'u')")
    con.execute(
        "INSERT INTO ratings(user_id,movie_id,rating,timestamp,source) "
        "VALUES(1,2,4.0,'2026-01-01 00:00:00','ui')"
    )
    con.commit()
    return con


def test_for_you_reserves_first_half_for_2000_plus():
    rows = [{"id": 1, "title": "old"}]
    merged = _prioritize_recent(_db(), rows, user_id=1, top_k=4)
    assert [row["id"] for row in merged][:2] == [4, 5]
    assert all((row.get("release_year") or 0) >= 2000 for row in merged[:2])
    assert 2 not in {row["id"] for row in merged}  # seen by user
    assert len(merged) == 4


def test_for_you_recent_helper_keeps_old_rows_when_no_recent_available():
    rows = [{"id": 1, "title": "old"}]
    con = _db()
    con.execute("UPDATE movies SET release_year = 1999")
    con.commit()
    assert _prioritize_recent(con, rows, user_id=1, top_k=3) == rows


def test_recent_priority_uses_recommendation_genres():
    con = _db()
    con.execute("INSERT INTO genres(id,name) VALUES(2,'Hoạt Hình')")
    con.execute("INSERT INTO movies(id,title,release_year,rating_avg,vote_count) VALUES(6,'Anime',2022,3.0,1)")
    con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(6,2)")
    con.commit()
    rows = [{"id": 99, "title": "seed", "genres": ["Hoạt Hình"]}]
    merged = _prioritize_recent(con, rows, user_id=1, top_k=4)
    assert merged[0]["id"] == 6
