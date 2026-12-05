from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.app.api import recommendations
from backend.app.api.movies import get_movies_by_genre
from backend.app.recommender.collaborative import CollaborativeRecommender
from backend.app.recommender.content_based import ContentBasedRecommender
from backend.app.recommender.popularity import PopularityRecommender

SCHEMA = Path("database/database.sql")


def _db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO genres(id,name) VALUES(1,'Hành Động')")
    con.execute("INSERT INTO genres(id,name) VALUES(20,'Phim Đen')")
    con.execute(
        "INSERT INTO movies(id,title,rating_avg,vote_count,ml_movie_id) VALUES(1,'Demo',4.0,10,NULL)"
    )
    con.execute(
        "INSERT INTO movies(id,title,rating_avg,vote_count,ml_movie_id) VALUES(100001,'Imported',5.0,5000,1)"
    )
    con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(1,1)")
    con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(100001,1)")
    con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(100001,20)")
    con.execute("INSERT INTO users(id,username) VALUES(1,'u')")
    con.execute(
        "INSERT INTO ratings(user_id,movie_id,rating,timestamp,source) "
        "VALUES(1,1,5.0,'2026-01-01 00:00:00','ui')"
    )
    con.commit()
    return con


def test_legacy_engines_do_not_crash_on_imported_ids():
    con = _db()
    assert PopularityRecommender().recommend(conn=con, top_k=10)
    assert ContentBasedRecommender().recommend(conn=con, movie_id=1, top_k=10)
    assert CollaborativeRecommender().recommend(conn=con, user_id=1, top_k=10)


def test_trending_demo_only_and_similar_imported_empty():
    con = _db()
    trending = recommendations._demo_only(con, PopularityRecommender(), 10)
    assert trending
    assert all(row["id"] == 1 for row in trending)
    assert recommendations.get_similar_movies(movie_id=100001, top_k=5, db=con) == []


def test_by_genre_puts_demo_first_and_limits():
    con = _db()
    rows = get_movies_by_genre(1, None, con)
    assert len(rows) == 2
    assert rows[0]["id"] == 1
    assert rows[1]["id"] == 100001
