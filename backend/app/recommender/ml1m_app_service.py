"""Serve the pretrained ML-1M hybrid over the app's SQLite catalog.

This module is intentionally torch-free at import time.  ``HybridService`` (and
therefore torch) is imported only inside ``_ensure_loaded`` so the FastAPI app
and its import-isolation tests do not pay the model import cost.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from ..database import get_db_connection
from . import experiment

DEFAULT_DATA_DIR = Path("data/ml-1m")
PLACEHOLDER_POSTER = "/placeholder-poster.svg"
MARKER_KEY = "ml1m_catalog_v1"
LOAD_ERROR_TTL_SECONDS = 30.0


def _read_marker(db: sqlite3.Connection) -> str | None:
    """Return the import marker value, tolerating a not-yet-migrated DB."""
    try:
        row = db.execute(
            "SELECT value FROM import_state WHERE key = ?", (MARKER_KEY,)
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    return None if row is None else str(row[0])


def _movie_payload(row: sqlite3.Row, score: float, reason: str | None) -> dict[str, Any]:
    genre_names = (
        [part.strip() for part in row["genre_names"].split(",") if part.strip()]
        if row["genre_names"]
        else []
    )
    return {
        "id": int(row["id"]),
        "item_id": int(row["id"]),
        "title": row["title"],
        "overview": row["overview"],
        "release_year": row["release_year"],
        "poster_url": row["poster_url"] or PLACEHOLDER_POSTER,
        "backdrop_url": row["backdrop_url"],
        "trailer_youtube_id": row["trailer_youtube_id"],
        "duration_minutes": row["duration_minutes"],
        "rating_avg": round(float(row["rating_avg"] or 0.0), 1),
        "vote_count": int(row["vote_count"] or 0),
        "genres": genre_names,
        "predicted_score": round(float(score), 6),
        "score": round(float(score), 6),
        "reason": reason,
        "source": "ml-1m",
    }


class ML1MAppService:
    """Map app users/items to the ML-1M artifact and return DB payloads."""

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        processed_dir: Path | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.processed_dir = (
            Path(processed_dir) if processed_dir is not None else experiment.PROCESSED_DIR
        )
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir is not None else experiment.ARTIFACTS_DIR
        )
        self._lock = threading.Lock()
        self._hybrid = None
        self._marker: str | None = None
        self._candidate_ids: tuple[int, ...] = ()
        self._load_error: Exception | None = None
        self._load_error_at: float | None = None

    def refresh(self) -> None:
        with self._lock:
            self._hybrid = None
            self._marker = None
            self._candidate_ids = ()
            self._load_error = None
            self._load_error_at = None

    def is_ready(self, db: sqlite3.Connection) -> bool:
        """Cheap DB-only check; False is never cached."""
        return _read_marker(db) is not None

    def _raise_cached_error(self) -> None:
        if self._load_error is None or self._load_error_at is None:
            return
        if time.monotonic() - self._load_error_at < LOAD_ERROR_TTL_SECONDS:
            raise self._load_error

    def _load_candidates(self, db: sqlite3.Connection, hybrid) -> tuple[int, ...]:
        imported = {
            int(row[0])
            for row in db.execute(
                "SELECT ml_movie_id FROM movies WHERE ml_movie_id IS NOT NULL"
            )
        }
        supported = set(hybrid.supported_item_ids)
        candidates = tuple(sorted(imported & supported))
        if not candidates:
            raise RuntimeError(
                "no imported ML-1M movie intersects the hybrid artifact vocabulary"
            )
        mapped_users = {
            int(row[0])
            for row in db.execute(
                "SELECT ml_user_id FROM users WHERE ml_user_id IS NOT NULL"
            )
        }
        if not mapped_users:
            raise RuntimeError("no app user has ml_user_id; run the importer first")
        missing = mapped_users - set(hybrid.supported_user_ids)
        if missing:
            raise RuntimeError(
                f"mapped ML-1M users missing from artifact: {sorted(missing)}"
            )
        return candidates

    def _ensure_loaded(self, db: sqlite3.Connection) -> None:
        marker = _read_marker(db)
        if marker is None:
            raise RuntimeError("ML-1M import marker is missing")
        if self._hybrid is not None:
            if marker != self._marker:
                with self._lock:
                    if self._hybrid is not None and marker != self._marker:
                        self._candidate_ids = self._load_candidates(db, self._hybrid)
                        self._marker = marker
            return

        self._raise_cached_error()
        with self._lock:
            if self._hybrid is not None:
                return
            self._raise_cached_error()
            try:
                from .hybrid_service import HybridService

                hybrid = HybridService(
                    data_dir=self.data_dir,
                    processed_dir=self.processed_dir,
                    artifacts_dir=self.artifacts_dir,
                )
                candidates = self._load_candidates(db, hybrid)
                self._hybrid = hybrid
                self._candidate_ids = candidates
                self._marker = marker
                self._load_error = None
                self._load_error_at = None
            except Exception as exc:
                self._load_error = exc
                self._load_error_at = time.monotonic()
                raise

    def recommend(
        self,
        db: sqlite3.Connection,
        user_id: int,
        top_k: int = 10,
        constraints: Any = None,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded(db)
        assert self._hybrid is not None

        user_row = db.execute(
            "SELECT ml_user_id FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        ml_user_id = int(user_row[0]) if user_row and user_row[0] is not None else None
        seen = {
            int(row[0])
            for row in db.execute(
                "SELECT m.ml_movie_id FROM ratings r "
                "JOIN movies m ON m.id = r.movie_id "
                "WHERE r.user_id = ? AND m.ml_movie_id IS NOT NULL",
                (user_id,),
            )
        }
        result = self._hybrid.recommend_result(
            user_id=user_id,
            top_k=top_k,
            constraints=constraints,
            candidate_item_ids=self._candidate_ids,
            exclude_item_ids=frozenset(seen),
            model_user_id=ml_user_id if ml_user_id is not None else -1,
        )
        if not result.items:
            return []

        ml_ids = [int(item.item_id) for item in result.items]
        placeholders = ",".join("?" for _ in ml_ids)
        rows = db.execute(
            f"SELECT m.*, GROUP_CONCAT(g.name, ', ') AS genre_names "
            f"FROM movies m LEFT JOIN movie_genres mg ON m.id = mg.movie_id "
            f"LEFT JOIN genres g ON mg.genre_id = g.id "
            f"WHERE m.ml_movie_id IN ({placeholders}) GROUP BY m.id",
            ml_ids,
        ).fetchall()
        by_ml_id = {int(row["ml_movie_id"]): row for row in rows}
        payload: list[dict[str, Any]] = []
        for item in result.items:
            row = by_ml_id.get(int(item.item_id))
            if row is None:
                continue
            payload.append(_movie_payload(row, item.score, item.reason))
        return payload

    def warmup(self) -> None:
        """Best-effort background warm-up; never raises to the lifespan caller."""
        con = get_db_connection()
        try:
            if not self.is_ready(con):
                return
            self._ensure_loaded(con)
        except Exception:
            return
        finally:
            con.close()
