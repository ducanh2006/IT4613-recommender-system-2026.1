from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.app.api.interactions import rate_movie
from backend.app.models.db_models import RateMovieRequest

SCHEMA = Path("database/database.sql")


def _db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute(
        "INSERT INTO movies(id,title,rating_avg,vote_count) VALUES(1,'Imported',4.4,1234)"
    )
    con.execute("INSERT INTO users(id,username) VALUES(1,'u')")
    con.commit()
    return con


def test_rate_imported_movie_does_not_touch_stats_and_marks_ui():
    con = _db()
    before = tuple(con.execute("SELECT rating_avg, vote_count FROM movies WHERE id=1").fetchone())
    rate_movie(RateMovieRequest(user_id=1, movie_id=1, rating=5.0), db=con)
    after = tuple(con.execute("SELECT rating_avg, vote_count FROM movies WHERE id=1").fetchone())
    assert after == before
    row = con.execute("SELECT source FROM ratings WHERE user_id=1 AND movie_id=1").fetchone()
    assert row["source"] == "ui"
