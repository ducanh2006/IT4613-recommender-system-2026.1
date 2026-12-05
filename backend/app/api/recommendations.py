import logging
import os
import sqlite3
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from ..database import get_db
from ..recommender.collaborative import CollaborativeRecommender
from ..recommender.content_based import ContentBasedRecommender
from ..recommender.ml1m_app_service import ML1MAppService
from ..recommender.popularity import PopularityRecommender

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])
logger = logging.getLogger(__name__)

popularity_engine = PopularityRecommender()
content_engine = ContentBasedRecommender()
hybrid_engine = CollaborativeRecommender()
ml1m_service = ML1MAppService()


def _engine_name() -> str:
    # Read per request so tests can monkeypatch the environment.
    return os.environ.get("RECSYS_ENGINE", "auto").strip().lower() or "auto"


def _demo_ids(db: sqlite3.Connection) -> set[int]:
    return {
        int(row[0])
        for row in db.execute("SELECT id FROM movies WHERE ml_movie_id IS NULL")
    }


def _demo_only(
    db: sqlite3.Connection,
    engine: Any,
    top_k: int,
    **kwargs: Any,
) -> list[dict]:
    """Run the legacy engine with enough candidates, then keep demo rows.

    Filtering after a small ``top_k`` would return too few rows when imported
    ML-1M movies outrank the demo rows. The demo DB is small, so asking for all
    movies is cheap and keeps the old UI behaviour.
    """
    total = int(db.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
    rows = engine.recommend(conn=db, top_k=max(top_k, total), **kwargs)
    demo = _demo_ids(db)
    filtered = [row for row in rows if int(row["id"]) in demo]
    return filtered[:top_k]


RECENT_SINCE = 2000


def _genre_affinity(db: sqlite3.Connection, user_id: int | None) -> dict[int, float]:
    """Weighted genre profile from the app's own ratings (works for mapped users)."""
    profile: dict[int, float] = {}
    if user_id is None:
        return profile
    for genre_id, rating in db.execute(
        "SELECT mg.genre_id, r.rating FROM ratings r "
        "JOIN movie_genres mg ON mg.movie_id = r.movie_id "
        "WHERE r.user_id = ?",
        (user_id,),
    ):
        weight = max(float(rating) - 2.5, 0.5)
        profile[int(genre_id)] = profile.get(int(genre_id), 0.0) + weight
    return profile


def _recent_payload(
    db: sqlite3.Connection,
    user_id: int | None,
    limit: int,
    seed_rows: list[dict] | None = None,
) -> list[dict]:
    """Movies from 2000 onward, ranked by the user's current recs then affinity.

    The hybrid output is the strongest available signal for a mapped ML-1M user;
    using it avoids a raw rating-count profile being dominated by broad genres
    (e.g. drama) instead of the user's actual animation/action preference.
    """
    current_year = datetime.now().year
    cursor = db.cursor()
    rows = cursor.execute(
        """
        SELECT m.*, GROUP_CONCAT(g.name, ', ') AS genre_names,
               GROUP_CONCAT(DISTINCT mg.genre_id) AS genre_ids
        FROM movies m
        LEFT JOIN movie_genres mg ON m.id = mg.movie_id
        LEFT JOIN genres g ON mg.genre_id = g.id
        WHERE m.release_year IS NOT NULL
          AND m.release_year >= ?
          AND m.release_year <= ?
        GROUP BY m.id;
        """,
        (RECENT_SINCE, current_year),
    ).fetchall()
    seen: set[int] = set()
    ratings: dict[int, float] = {}
    if user_id is not None:
        for row in db.execute(
            "SELECT movie_id, rating FROM ratings WHERE user_id = ?", (user_id,)
        ):
            seen.add(int(row[0]))
            ratings[int(row[0])] = float(row[1])

    preferred: dict[str, float] = {}
    for seed in seed_rows or []:
        for genre in seed.get("genres") or []:
            preferred[str(genre)] = preferred.get(str(genre), 0.0) + 1.0
    affinity = _genre_affinity(db, user_id) if not preferred else {}

    ranked = []
    for row in rows:
        if int(row["id"]) in seen:
            continue
        names = (
            [part.strip() for part in row["genre_names"].split(",") if part.strip()]
            if row["genre_names"]
            else []
        )
        genre_ids = (
            [int(part) for part in row["genre_ids"].split(",") if part]
            if row["genre_ids"]
            else []
        )
        preference = sum(preferred.get(name, 0.0) for name in names)
        preference += sum(affinity.get(genre_id, 0.0) for genre_id in genre_ids)
        ranked.append((preference, row))
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            -(pair[1]["release_year"] or 0),
            -float(pair[1]["rating_avg"] or 0.0),
            -int(pair[1]["vote_count"] or 0),
            int(pair[1]["id"]),
        )
    )

    payload = []
    for _, row in ranked[:limit]:
        genres = (
            [part.strip() for part in row["genre_names"].split(",") if part.strip()]
            if row["genre_names"]
            else []
        )
        payload.append(
            {
                "id": int(row["id"]),
                "title": row["title"],
                "overview": row["overview"],
                "release_year": row["release_year"],
                "poster_url": row["poster_url"] or "/placeholder-poster.svg",
                "backdrop_url": row["backdrop_url"],
                "trailer_youtube_id": row["trailer_youtube_id"],
                "duration_minutes": row["duration_minutes"],
                "rating_avg": round(float(row["rating_avg"] or 0.0), 1),
                "vote_count": int(row["vote_count"] or 0),
                "genres": genres,
                "user_rating": ratings.get(int(row["id"])),
                "score": 0.0,
                "predicted_score": None,
                "reason": "recent_priority:>=2000",
                "source": "recent",
            }
        )
    return payload


def _prioritize_recent(
    db: sqlite3.Connection,
    rows: list[dict],
    user_id: int | None,
    top_k: int,
) -> list[dict]:
    """Reserve the first half of the For You row for 2000+ titles."""
    recent = _recent_payload(db, user_id, max(top_k, 20), seed_rows=rows)
    if not recent:
        return rows[:top_k]
    recent_slots = min(len(recent), (top_k + 1) // 2)
    merged = list(recent[:recent_slots])
    ids = {int(row["id"]) for row in merged}
    for row in rows:
        if len(merged) >= top_k:
            break
        if int(row["id"]) not in ids:
            merged.append(row)
            ids.add(int(row["id"]))
    for row in recent[recent_slots:]:
        if len(merged) >= top_k:
            break
        if int(row["id"]) not in ids:
            merged.append(row)
            ids.add(int(row["id"]))
    return merged


def _fallback_for_you(
    db: sqlite3.Connection, user_id: int | None, top_k: int
) -> list[dict]:
    rows = _demo_only(db, hybrid_engine, top_k, user_id=user_id)
    return _prioritize_recent(db, rows, user_id, top_k)


@router.get("/trending")
def get_trending_movies(
    top_k: int = Query(10, ge=1, le=50),
    db: sqlite3.Connection = Depends(get_db),
):
    """Top thịnh hành; the legacy demo engine remains the source of truth."""
    return _demo_only(db, popularity_engine, top_k)


@router.get("/for-you")
def get_personalized_movies(
    user_id: Optional[int] = None,
    top_k: int = Query(10, ge=1, le=50),
    db: sqlite3.Connection = Depends(get_db),
):
    """Personalized row; ML-1M hybrid when available, legacy fallback otherwise."""
    engine = _engine_name()

    # Guests always use the legacy demo engine.
    if user_id is None:
        return _fallback_for_you(db, None, top_k)

    if engine == "legacy":
        return _fallback_for_you(db, user_id, top_k)

    if ml1m_service.is_ready(db):
        try:
            rows = ml1m_service.recommend(db, user_id=user_id, top_k=top_k)
            return _prioritize_recent(db, rows, user_id, top_k)
        except Exception as exc:
            logger.exception("ML-1M for-you failed: %s", exc)
            if engine == "ml1m":
                raise HTTPException(status_code=503, detail="ML-1M recommendation unavailable") from exc
            return _fallback_for_you(db, user_id, top_k)

    if engine == "ml1m":
        raise HTTPException(status_code=503, detail="ML-1M catalog is not imported")
    return _fallback_for_you(db, user_id, top_k)


@router.get("/similar/{movie_id}")
def get_similar_movies(
    movie_id: int,
    top_k: int = Query(10, ge=1, le=50),
    db: sqlite3.Connection = Depends(get_db),
):
    """Similar row; imported ML-1M movies intentionally have no legacy result."""
    row = db.execute(
        "SELECT ml_movie_id FROM movies WHERE id = ?", (movie_id,)
    ).fetchone()
    if row is not None and row[0] is not None:
        return []
    return _demo_only(db, content_engine, top_k, movie_id=movie_id)
