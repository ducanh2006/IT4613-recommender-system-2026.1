from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi import HTTPException

from backend.app.api import recommendations

SCHEMA = Path("database/database.sql")


def _db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO movies(id,title,ml_movie_id) VALUES(1,'Demo',NULL)")
    con.execute("INSERT INTO movies(id,title,ml_movie_id) VALUES(100001,'Imported',1)")
    con.commit()
    return con


class FakeEngine:
    def recommend(self, conn, top_k=10, **kwargs):
        return [{"id": 100001}, {"id": 1}]


def test_demo_only_filters_before_slicing():
    con = _db()
    assert recommendations._demo_only(con, FakeEngine(), top_k=1) == [{"id": 1}]


def test_strict_engine_returns_503_when_not_ready(monkeypatch):
    con = _db()
    monkeypatch.setenv("RECSYS_ENGINE", "ml1m")
    monkeypatch.setattr(recommendations.ml1m_service, "is_ready", lambda db: False)
    with pytest.raises(HTTPException) as exc:
        recommendations.get_personalized_movies(user_id=1, top_k=1, db=con)
    assert exc.value.status_code == 503


def test_auto_falls_back_to_legacy(monkeypatch):
    con = _db()
    monkeypatch.setenv("RECSYS_ENGINE", "auto")
    monkeypatch.setattr(recommendations.ml1m_service, "is_ready", lambda db: False)
    sentinel = [{"id": 1, "source": "legacy"}]
    monkeypatch.setattr(recommendations, "_fallback_for_you", lambda db, user_id, top_k: sentinel)
    assert recommendations.get_personalized_movies(user_id=1, top_k=1, db=con) == sentinel


def test_guest_always_legacy_even_in_ml1m_mode(monkeypatch):
    con = _db()
    monkeypatch.setenv("RECSYS_ENGINE", "ml1m")
    sentinel = [{"id": 1, "source": "legacy"}]
    monkeypatch.setattr(recommendations, "_fallback_for_you", lambda db, user_id, top_k: sentinel)
    assert recommendations.get_personalized_movies(user_id=None, top_k=1, db=con) == sentinel


def test_similar_imported_returns_empty():
    con = _db()
    assert recommendations.get_similar_movies(movie_id=100001, top_k=1, db=con) == []
