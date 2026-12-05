"""Import a MovieLens-1M catalog slice into the local demo database.

The importer is intentionally additive: it adds ML-1M movies, maps a small
fixed set of demo users to ML-1M users, and imports their ratings.  It never
trains a model; the serving layer uses the already-generated hybrid artifacts.

Run from the project root::

    python -m database.import_ml1m_catalog --movie-count 500 --backup
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend.app.recommender.loaders.ml1m import MovieLens1MLoader
from database.passwords import hash_password

MARKER_KEY = "ml1m_catalog_v1"
DEFAULT_PASSWORD = "123456"
PLACEHOLDER_POSTER = "/placeholder-poster.svg"
PLACEHOLDER_OVERVIEW = "Phim trong MovieLens-1M. Chưa có mô tả chi tiết."
ML_ID_OFFSET = 100_000
DEFAULT_COLD_USERNAME = "charlie"
DEFAULT_MAPPED_USERS = 9
DISPLAY_NAMES = {
    "alice": "Alice Nguyen (Hành Động / Viễn Tưởng)",
    "bob": "Bob Tran (Hoạt Hình / Gia Đình)",
    "dave": "Dave Pham (Khoa Học Viễn Tưởng / Phiêu Lưu)",
}

# ML-1M genre names -> the demo DB's Vietnamese genre ids.
GENRE_MAP = {
    "Action": 1,
    "Sci-Fi": 2,
    "Adventure": 3,
    "Animation": 4,
    "Drama": 5,
    "Horror": 6,
    "Comedy": 7,
    "Romance": 8,
    "Crime": 9,
    "Documentary": 10,
    "Children's": 11,
    "Fantasy": 12,
    "Musical": 14,
    "Mystery": 15,
    "Thriller": 16,
    "War": 17,
    "Western": 18,
}
FILM_NOIR_ID = 20
FILM_NOIR_NAME = "Phim Đen"
_YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*$")


@dataclass
class ImportReport:
    n_movies: int = 0
    n_users: int = 0
    n_ratings: int = 0
    deleted_by_source: dict[str, int] = field(default_factory=dict)
    skipped_unknown_genres: int = 0
    dry_run: bool = False


def normalize_title(raw: object) -> str:
    """Turn ``Godfather, The (1972)`` into ``The Godfather``."""
    title = _YEAR_RE.sub("", str(raw)).strip()
    for suffix, article in ((", The", "The"), (", A", "A"), (", An", "An")):
        if title.lower().endswith(suffix.lower()):
            title = f"{article} {title[:-len(suffix)].strip()}"
            break
    return " ".join(title.split())


def parse_year(raw: object) -> int | None:
    match = _YEAR_RE.search(str(raw))
    return int(match.group(1)) if match else None


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in con.execute(f"PRAGMA table_info({table})")}


def _ensure_column(con: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    if column not in _columns(con, table):
        con.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def _duplicate_values(con: sqlite3.Connection, table: str, column: str) -> list[object]:
    return [
        row[0]
        for row in con.execute(
            f"SELECT {column} FROM {table} "
            f"WHERE {column} IS NOT NULL GROUP BY {column} HAVING COUNT(*) > 1"
        )
    ]


def _has_unique_rating_index(con: sqlite3.Connection) -> bool:
    for row in con.execute("PRAGMA index_list('ratings')"):
        if not row[2]:
            continue
        columns = [
            info[2] for info in con.execute(f"PRAGMA index_info('{row[1]}')")
        ]
        if set(columns) == {"user_id", "movie_id"}:
            return True
    return False


def ensure_schema(con: sqlite3.Connection) -> None:
    """Migrate an existing DB in place; no ALTER statements live in schema.sql."""
    _ensure_column(con, "users", "ml_user_id", "ml_user_id INTEGER")
    _ensure_column(con, "movies", "ml_movie_id", "ml_movie_id INTEGER")
    _ensure_column(con, "movies", "tmdb_id", "tmdb_id INTEGER")
    _ensure_column(con, "movies", "imdb_id", "imdb_id TEXT")
    _ensure_column(con, "ratings", "source", "source TEXT NOT NULL DEFAULT 'ui'")
    con.execute(
        "CREATE TABLE IF NOT EXISTS import_state ("
        "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )

    for table, column, index in (
        ("movies", "ml_movie_id", "idx_movies_ml_movie_id_unique"),
        ("users", "ml_user_id", "idx_users_ml_user_id_unique"),
    ):
        duplicates = _duplicate_values(con, table, column)
        if duplicates:
            raise ImportError(
                f"duplicate {table}.{column} values: {duplicates[:10]}; "
                "fix the DB before creating the unique index"
            )
        con.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS {index} ON {table}({column})"
        )

    if not _has_unique_rating_index(con):
        duplicates = con.execute(
            "SELECT user_id, movie_id FROM ratings "
            "GROUP BY user_id, movie_id HAVING COUNT(*) > 1"
        ).fetchall()
        if duplicates:
            raise ImportError(
                "ratings has duplicate (user_id, movie_id) rows; "
                "cannot create the required unique index"
            )
        con.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_ratings_user_movie_unique "
            "ON ratings(user_id, movie_id)"
        )


def _marker(con: sqlite3.Connection) -> dict | None:
    row = con.execute(
        "SELECT value FROM import_state WHERE key = ?", (MARKER_KEY,)
    ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except (TypeError, ValueError):
        return {}


def _selected_item_ids(
    ratings: pd.DataFrame,
    movie_count: int,
    mapped_ml_user_ids: list[int],
) -> set[int]:
    counts = ratings.groupby("item_id").size()
    selected = set(counts.sort_values(ascending=False).head(movie_count).index.tolist())
    # Ensure every mapped user has at least five rated items in the demo catalog.
    for user_id in mapped_ml_user_ids:
        user_rows = ratings[ratings["user_id"] == user_id]
        owned = set(user_rows["item_id"]).intersection(selected)
        if len(owned) >= 5:
            continue
        extras = (
            user_rows.assign(rating=user_rows["rating"].astype(float))
            .sort_values(["rating", "timestamp"], ascending=[False, False])
        )
        for item_id in extras["item_id"].tolist():
            if item_id not in selected:
                selected.add(int(item_id))
            if len(owned) >= 5:
                break
            owned.add(int(item_id))
    return selected


def _upsert_user(
    con: sqlite3.Connection,
    username: str,
    ml_user_id: int | None,
    *,
    full_name: str,
) -> int:
    if ml_user_id is not None:
        conflict = con.execute(
            "SELECT username FROM users WHERE ml_user_id = ? AND username != ?",
            (ml_user_id, username),
        ).fetchone()
        if conflict:
            raise ImportError(
                f"ml_user_id={ml_user_id} already belongs to {conflict[0]!r}"
            )
    row = con.execute(
        "SELECT id FROM users WHERE username = ?", (username,)
    ).fetchone()
    if row:
        con.execute(
            "UPDATE users SET ml_user_id = ?, full_name = ? WHERE id = ?",
            (ml_user_id, full_name, row[0]),
        )
        return int(row[0])
    cursor = con.execute(
        "INSERT INTO users (username, password, full_name, avatar_url, ml_user_id) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            username,
            hash_password(DEFAULT_PASSWORD),
            full_name,
            "https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?w=150",
            ml_user_id,
        ),
    )
    return int(cursor.lastrowid)


def _upsert_movie(
    con: sqlite3.Connection,
    movie_row: pd.Series,
    stats: dict[int, tuple[float, int]],
    genre_ids: list[int],
    *,
    dry_run: bool,
    skipped_genres: list[str],
) -> int:
    ml_id = int(movie_row["item_id"])
    db_id = ML_ID_OFFSET + ml_id
    rating_avg, vote_count = stats.get(ml_id, (0.0, 0))
    title = normalize_title(movie_row["title"])
    year = parse_year(movie_row["title"])
    if not dry_run:
        con.execute(
            """
            INSERT INTO movies (
                id, title, overview, release_year, poster_url, backdrop_url,
                trailer_youtube_id, duration_minutes, rating_avg, vote_count,
                ml_movie_id
            ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?)
            ON CONFLICT(ml_movie_id) DO UPDATE SET
                title = excluded.title,
                release_year = excluded.release_year,
                rating_avg = excluded.rating_avg,
                vote_count = excluded.vote_count,
                poster_url = CASE
                    WHEN movies.poster_url IS NULL
                         OR movies.poster_url = ''
                         OR movies.poster_url = ?
                    THEN excluded.poster_url
                    ELSE movies.poster_url
                END,
                overview = CASE
                    WHEN movies.overview IS NULL
                         OR movies.overview = ''
                         OR movies.overview LIKE 'Phim trong MovieLens-1M%'
                    THEN excluded.overview
                    ELSE movies.overview
                END
            """,
            (
                db_id,
                title,
                PLACEHOLDER_OVERVIEW,
                year,
                PLACEHOLDER_POSTER,
                rating_avg,
                vote_count,
                ml_id,
                PLACEHOLDER_POSTER,
            ),
        )
        # The upsert preserves the existing id when ml_movie_id already exists.
        stored = con.execute(
            "SELECT id FROM movies WHERE ml_movie_id = ?", (ml_id,)
        ).fetchone()
        db_id = int(stored[0])
        con.execute("DELETE FROM movie_genres WHERE movie_id = ?", (db_id,))
        con.executemany(
            "INSERT OR IGNORE INTO movie_genres (movie_id, genre_id) VALUES (?, ?)",
            [(db_id, genre_id) for genre_id in genre_ids],
        )
    for genre_name in str(movie_row["genres"]).split("|"):
        if genre_name and genre_name not in GENRE_MAP and genre_name != "Film-Noir":
            skipped_genres.append(genre_name)
    return db_id


def _timestamp(value: object) -> str:
    return datetime.fromtimestamp(int(value), tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def run_import(
    con: sqlite3.Connection,
    *,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    user_map: dict[str, int],
    cold_username: str,
    movie_count: int = 500,
    dry_run: bool = False,
) -> ImportReport:
    """Core importer used by both the CLI and tests.

    ``user_map`` maps demo usernames to ML-1M user ids.  The CLI always passes
    exactly nine entries; tests may pass one or two.
    """
    ensure_schema(con)
    report = ImportReport(dry_run=dry_run)
    marker = _marker(con)
    first_import = marker is None

    mapped_user_ids = sorted(set(user_map.values()))
    if len(mapped_user_ids) != len(user_map):
        raise ImportError("user_map has duplicate ML-1M user ids")
    if any(user_id not in set(ratings["user_id"].tolist()) for user_id in mapped_user_ids):
        raise ImportError("a mapped ML-1M user has no ratings")

    selected = _selected_item_ids(ratings, movie_count, mapped_user_ids)
    report.n_movies = len(selected)

    known_users = set(ratings["user_id"].unique().tolist())
    if cold_username in user_map:
        raise ValueError("cold_username must not be in user_map")
    if any(user_id not in known_users for user_id in mapped_user_ids):
        raise ImportError("mapped user missing from ML-1M ratings")

    if not dry_run:
        placeholders = ",".join("?" for _ in user_map)
        con.execute(
            f"UPDATE users SET ml_user_id = NULL WHERE username IN ({placeholders})",
            list(user_map),
        )

    app_user_ids: dict[str, int] = {}
    for username, ml_user_id in user_map.items():
        if dry_run:
            row = con.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            app_user_ids[username] = int(row[0]) if row else 0
        else:
            app_user_ids[username] = _upsert_user(
                con,
                username,
                ml_user_id,
                full_name=DISPLAY_NAMES.get(username, f"ML-1M user {ml_user_id}"),
            )
        report.n_users += 1
    if not dry_run:
        _upsert_user(
            con,
            cold_username,
            None,
            full_name="Charlie Le (User mới - Demo Cold Start)",
        )
    report.n_users += 1

    target_app_ids = list(app_user_ids.values())
    if first_import:
        placeholders = ",".join("?" for _ in target_app_ids)
        rows = con.execute(
            f"SELECT source, COUNT(*) FROM ratings WHERE user_id IN ({placeholders}) "
            "GROUP BY source",
            target_app_ids,
        ).fetchall()
        report.deleted_by_source = {str(source): int(count) for source, count in rows}
        cold_row = con.execute(
            "SELECT id FROM users WHERE username = ?", (cold_username,)
        ).fetchone()
        if cold_row:
            cold_id = int(cold_row[0])
            cold_rows = con.execute(
                "SELECT source, COUNT(*) FROM ratings WHERE user_id = ? GROUP BY source",
                (cold_id,),
            ).fetchall()
            for source, count in cold_rows:
                report.deleted_by_source[str(source)] = (
                    report.deleted_by_source.get(str(source), 0) + int(count)
                )
        if not dry_run:
            placeholders = ",".join("?" for _ in target_app_ids)
            con.execute(
                f"DELETE FROM ratings WHERE user_id IN ({placeholders})",
                target_app_ids,
            )
            cold_row = con.execute(
                "SELECT id FROM users WHERE username = ?", (cold_username,)
            ).fetchone()
            if cold_row:
                con.execute("DELETE FROM ratings WHERE user_id = ?", (cold_row[0],))
    else:
        placeholders = ",".join("?" for _ in target_app_ids)
        rows = con.execute(
            f"SELECT source, COUNT(*) FROM ratings WHERE user_id IN ({placeholders}) "
            "AND source IN ('seed_demo', 'ml1m_import') GROUP BY source",
            target_app_ids,
        ).fetchall()
        report.deleted_by_source = {str(source): int(count) for source, count in rows}
        if not dry_run:
            con.execute(
                f"DELETE FROM ratings WHERE user_id IN ({placeholders}) "
                "AND source IN ('seed_demo', 'ml1m_import')",
                target_app_ids,
            )

    # Movie metadata + stats from the full ML-1M ratings.
    rating_counts = ratings.groupby("item_id")["rating"].agg(["mean", "count"])
    stats = {
        int(item_id): (float(row["mean"]), int(row["count"]))
        for item_id, row in rating_counts.iterrows()
    }
    movie_frame = movies.set_index("item_id", drop=False)
    existing_genres = {
        row[1]: int(row[0]) for row in con.execute("SELECT id, name FROM genres")
    }
    if FILM_NOIR_NAME not in existing_genres and not dry_run:
        con.execute("INSERT OR IGNORE INTO genres (id, name) VALUES (?, ?)", (FILM_NOIR_ID, FILM_NOIR_NAME))
        existing_genres[FILM_NOIR_NAME] = FILM_NOIR_ID
    genre_ids_by_name = dict(GENRE_MAP)
    if FILM_NOIR_NAME in existing_genres or not dry_run:
        genre_ids_by_name["Film-Noir"] = FILM_NOIR_ID

    skipped: list[str] = []
    for item_id in sorted(selected):
        if item_id not in movie_frame.index:
            continue
        row = movie_frame.loc[item_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        genre_ids = []
        for genre_name in str(row["genres"]).split("|"):
            if not genre_name:
                continue
            mapped = genre_ids_by_name.get(genre_name)
            if mapped is None:
                skipped.append(genre_name)
            else:
                genre_ids.append(mapped)
        _upsert_movie(
            con,
            row,
            stats,
            genre_ids,
            dry_run=dry_run,
            skipped_genres=skipped,
        )
    report.skipped_unknown_genres = len(set(skipped))

    if not dry_run:
        # Import ratings for selected movies only; preserve UI ratings.
        for username, ml_user_id in user_map.items():
            app_id = app_user_ids[username]
            user_rows = ratings[
                (ratings["user_id"] == ml_user_id)
                & (ratings["item_id"].isin(selected))
            ]
            for rating_row in user_rows.itertuples(index=False):
                movie_row = con.execute(
                    "SELECT id FROM movies WHERE ml_movie_id = ?",
                    (int(rating_row.item_id),),
                ).fetchone()
                if not movie_row:
                    continue
                existing = con.execute(
                    "SELECT source FROM ratings WHERE user_id = ? AND movie_id = ?",
                    (app_id, movie_row[0]),
                ).fetchone()
                if existing and existing[0] == "ui":
                    continue
                con.execute(
                    """
                    INSERT INTO ratings (user_id, movie_id, rating, timestamp, source)
                    VALUES (?, ?, ?, ?, 'ml1m_import')
                    ON CONFLICT(user_id, movie_id) DO UPDATE SET
                        rating = excluded.rating,
                        timestamp = excluded.timestamp,
                        source = 'ml1m_import'
                    WHERE ratings.source = 'ml1m_import'
                    """,
                    (
                        app_id,
                        movie_row[0],
                        float(rating_row.rating),
                        _timestamp(rating_row.timestamp),
                    ),
                )
                report.n_ratings += 1
        marker_value = {
            "version": 1,
            "n_movies": len(selected),
            "max_ml_id": max(selected) if selected else 0,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        con.execute(
            "INSERT INTO import_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (MARKER_KEY, json.dumps(marker_value, ensure_ascii=False)),
        )
        con.commit()
    return report


def _default_user_map() -> dict[str, int]:
    """Curated ML-1M users whose histories match the demo personas.

    The three persona users were selected by both rating history and the
    genres of the hybrid top-10 on the 500-movie catalog:
    Alice -> action/sci-fi, Bob -> animation/family, Dave -> sci-fi.
    The remaining six users are diverse fillers for the demo.
    """
    return {
        "alice": 4085,
        "bob": 1926,
        "dave": 195,
        "ml1m_4": 4277,
        "ml1m_5": 1120,
        "ml1m_6": 2909,
        "ml1m_7": 1680,
        "ml1m_8": 549,
        "ml1m_9": 4213,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("database/app.db"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--movie-count", type=int, default=500)
    parser.add_argument("--mapped-users", type=int, default=DEFAULT_MAPPED_USERS)
    parser.add_argument("--cold-username", default=DEFAULT_COLD_USERNAME)
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.mapped_users != DEFAULT_MAPPED_USERS:
        parser.error(f"--mapped-users must be {DEFAULT_MAPPED_USERS}")
    if args.movie_count < 1:
        parser.error("--movie-count must be positive")

    loader = MovieLens1MLoader(args.data_dir)
    ratings = loader.read_ratings()
    movies = loader.read_movies()
    users = loader.read_users()
    if users.empty:
        raise SystemExit("ML-1M users.dat is empty or missing")
    user_map = _default_user_map()
    mapped_ids = set(user_map.values())
    raw_users = set(ratings["user_id"].unique().tolist())
    missing = mapped_ids - raw_users
    if missing:
        raise SystemExit(f"mapped ML-1M users missing from ratings: {sorted(missing)}")

    args.db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(args.db)
    try:
        if args.backup and not args.dry_run:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = args.db.with_name(f"{args.db.name}.bak-{stamp}")
            with sqlite3.connect(backup) as dst:
                con.backup(dst)
            print(f"[*] Backup: {backup}")
        report = run_import(
            con,
            ratings=ratings,
            movies=movies,
            user_map=user_map,
            cold_username=args.cold_username,
            movie_count=args.movie_count,
            dry_run=args.dry_run,
        )
    finally:
        con.close()

    print(
        f"[+] movies={report.n_movies} users={report.n_users} "
        f"ratings={report.n_ratings} dry_run={report.dry_run}"
    )
    if report.deleted_by_source:
        print(f"[*] deleted_by_source={report.deleted_by_source}")
    if report.skipped_unknown_genres:
        print(f"[!] unknown genre links skipped: {report.skipped_unknown_genres}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
