from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.app.recommender.contracts import (
    Recommendation,
    RecommendationMode,
    RecommendationRequest,
    RecommendationResult,
)
from backend.app.recommender.ml1m_app_service import ML1MAppService

SCHEMA = Path("database/database.sql")


def _db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO users(id,username,ml_user_id) VALUES(1,'mapped',1)")
    con.execute("INSERT INTO users(id,username,ml_user_id) VALUES(2,'cold',NULL)")
    con.execute(
        "INSERT INTO movies(id,title,overview,release_year,poster_url,rating_avg,vote_count,ml_movie_id) "
        "VALUES(100001,'The Godfather','',1972,NULL,4.5,100,1)"
    )
    con.execute(
        "INSERT INTO movies(id,title,overview,release_year,poster_url,rating_avg,vote_count,ml_movie_id) "
        "VALUES(100002,'The Matrix','',1999,NULL,4.2,200,2)"
    )
    con.execute("INSERT INTO genres(id,name) VALUES(1,'Hành Động')")
    con.execute("INSERT INTO movie_genres(movie_id,genre_id) VALUES(100001,1)")
    con.execute(
        "INSERT INTO ratings(user_id,movie_id,rating,timestamp,source) "
        "VALUES(1,100002,4.0,'2026-01-01 00:00:00','ui')"
    )
    con.execute(
        "INSERT INTO import_state(key,value) VALUES('ml1m_catalog_v1','{\"version\":1}')"
    )
    con.commit()
    return con


class FakeHybrid:
    def __init__(self, supported_items=(1, 2), supported_users=(1,)):
        self.supported_item_ids = tuple(supported_items)
        self.supported_user_ids = frozenset(supported_users)
        self.calls = []

    def recommend_result(self, **kwargs):
        self.calls.append(kwargs)
        request = RecommendationRequest(
            mode=RecommendationMode.PERSONALIZED,
            user_id=kwargs.get("model_user_id"),
            top_k=kwargs["top_k"],
            candidate_item_ids=kwargs.get("candidate_item_ids"),
            exclude_item_ids=kwargs.get("exclude_item_ids") or frozenset(),
        )
        item = Recommendation(item_id=1, score=0.9, rank=1, reason="tier3:test")
        return RecommendationResult(
            request=request,
            items=(item,),
            model_name="hybrid_3tier",
            model_version="1.0.0",
        )


def _service(db, hybrid):
    service = ML1MAppService()
    service._hybrid = hybrid
    service._marker = '{"version":1}'
    service._candidate_ids = (1, 2)
    return service


def test_candidate_intersection_and_missing_user():
    con = _db()
    service = ML1MAppService()
    hybrid = FakeHybrid(supported_items=(2,), supported_users=(1,))
    assert service._load_candidates(con, hybrid) == (2,)

    bad = FakeHybrid(supported_items=(1,), supported_users=(99,))
    with pytest.raises(RuntimeError, match="missing from artifact"):
        service._load_candidates(con, bad)


def test_recommend_maps_db_payload_and_cold_user():
    con = _db()
    hybrid = FakeHybrid()
    service = _service(con, hybrid)
    payload = service.recommend(con, user_id=1, top_k=1)
    assert len(payload) == 1
    row = payload[0]
    assert row["id"] == 100001
    assert row["title"] == "The Godfather"
    assert row["predicted_score"] == 0.9
    assert row["rating_avg"] == 4.5
    assert row["genres"] == ["Hành Động"]
    call = hybrid.calls[-1]
    assert call["model_user_id"] == 1
    assert 2 in call["exclude_item_ids"]
    assert set(call["candidate_item_ids"]) == {1, 2}

    service.recommend(con, user_id=2, top_k=1)
    assert hybrid.calls[-1]["model_user_id"] == -1


def test_is_ready_uses_marker_and_missing_marker_is_false():
    con = _db()
    service = ML1MAppService()
    assert service.is_ready(con) is True
    con.execute("DELETE FROM import_state")
    con.commit()
    assert service.is_ready(con) is False


def test_marker_change_reloads_candidate_without_reloading_model():
    con = _db()
    hybrid = FakeHybrid()
    service = _service(con, hybrid)
    service._marker = "old"
    service._candidate_ids = (1,)
    service._ensure_loaded(con)
    assert set(service._candidate_ids) == {1, 2}
    assert service._marker != "old"
