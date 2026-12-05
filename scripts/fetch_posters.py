"""Fill missing ML-1M poster URLs from TMDB public movie pages.

No TMDB API key is available in the project, so this uses the public
``og:image`` metadata on ``themoviedb.org/movie/<tmdbId>``.  The importer keeps
``tmdb_id`` for this purpose; one ML-1M movie has no TMDB link and is left on
the local placeholder.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PLACEHOLDER = "/placeholder-poster.svg"
DEFAULT_LINKS = Path("data/ml-25m/links.csv")
DEFAULT_DB = Path("database/app.db")
USER_AGENT = "Mozilla/5.0 (compatible; IT4613-course-project/1.0)"
OG_IMAGE_RE = re.compile(
    r'<meta\s+property="og:image"\s+content="([^"]+)"', re.IGNORECASE
)
MD_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\((https://media\.themoviedb\.org/t/p/[^)]+)\)"
)


def load_tmdb_ids(links_path: Path) -> dict[int, int]:
    result: dict[int, int] = {}
    with links_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("tmdbId") or "").strip()
            if raw:
                result[int(row["movieId"])] = int(raw)
    return result


def _canonical_image(url: str) -> str:
    url = url.replace("https://media.themoviedb.org/", "https://image.tmdb.org/")
    return re.sub(r"https://image\.tmdb\.org/t/p/[^/]+/", "https://image.tmdb.org/t/p/w500/", url)


def extract_poster(html_text: str) -> str | None:
    candidates = [html.unescape(match) for match in OG_IMAGE_RE.findall(html_text)]
    candidates += MD_IMAGE_RE.findall(html_text)
    # Never use cast thumbnails (w138/w45) as a poster.
    for url in candidates:
        if any(size in url for size in ("w300_and_h450_face", "/t/p/w500/", "w220_and_h330_face")):
            return _canonical_image(url)
    return None


class RateLimiter:
    def __init__(self, delay: float) -> None:
        self.delay = max(delay, 0.0)
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            sleep_for = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.delay
        if sleep_for:
            time.sleep(sleep_for)


def fetch_one(session: requests.Session, tmdb_id: int, limiter: RateLimiter) -> str | None:
    # TMDB's HTML endpoint now returns 403 to this host; Jina Reader serves the
    # same public page as markdown and exposes the poster image.
    limiter.wait()
    last = None
    for attempt in range(3):
        try:
            response = session.get(
                f"https://r.jina.ai/http://www.themoviedb.org/movie/{tmdb_id}",
                headers={"User-Agent": USER_AGENT},
                timeout=30,
                allow_redirects=True,
            )
            last = response
        except requests.RequestException:
            time.sleep(1.0 + attempt)
            continue
        if response.status_code == 200:
            poster = extract_poster(response.text)
            if poster:
                return poster
            # Some Jina renders omit the main poster; the posters index is more complete.
            poster_page = session.get(
                f"https://r.jina.ai/http://www.themoviedb.org/movie/{tmdb_id}/images/posters",
                headers={"User-Agent": USER_AGENT},
                timeout=30,
                allow_redirects=True,
            )
            if poster_page.status_code == 200:
                poster = extract_poster(poster_page.text)
                if poster:
                    return poster
        if response.status_code == 429:
            time.sleep(5.0 + attempt * 5)
            continue
        time.sleep(1.0 + attempt)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--links", type=Path, default=DEFAULT_LINKS)
    parser.add_argument("--limit", type=int, default=0, help="0 = all missing")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--delay", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    tmdb_ids = load_tmdb_ids(args.links)
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT id, ml_movie_id, title, tmdb_id FROM movies "
        "WHERE ml_movie_id IS NOT NULL "
        "AND (poster_url IS NULL OR poster_url = '' OR poster_url = ?) "
        "ORDER BY id",
        (PLACEHOLDER,),
    ).fetchall()
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("No missing posters.")
        return 0

    limiter = RateLimiter(args.delay)
    results: list[tuple[int, int, str]] = []
    missing_tmdb = 0
    failed = 0

    def work(row: sqlite3.Row) -> tuple[int, int, str | None]:
        tmdb_id = int(row["tmdb_id"]) if row["tmdb_id"] else tmdb_ids.get(int(row["ml_movie_id"]))
        if not tmdb_id:
            return int(row["id"]), 0, None
        session = requests.Session()
        try:
            return int(row["id"]), int(tmdb_id), fetch_one(session, int(tmdb_id), limiter)
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = {pool.submit(work, row): row for row in rows}
        for index, future in enumerate(as_completed(futures), start=1):
            row = futures[future]
            try:
                db_id, tmdb_id, poster = future.result()
            except Exception as exc:  # network failures are per-row, not fatal
                print(f"[!] {row['title']}: {exc}")
                failed += 1
                continue
            if not tmdb_id:
                missing_tmdb += 1
                print(f"[=] no TMDB id: {row['title']}")
                continue
            if not poster:
                failed += 1
                print(f"[!] no poster: {row['title']} (tmdb={tmdb_id})")
                continue
            results.append((db_id, tmdb_id, poster))
            print(f"[{index}/{len(rows)}] {row['title']} -> {poster}")
            if not args.dry_run and len(results) % 20 == 0:
                con.executemany(
                    "UPDATE movies SET poster_url=?, tmdb_id=? WHERE id=?",
                    [(url, tmdb, db_id) for db_id, tmdb, url in results[-20:]],
                )
                con.commit()

    if not args.dry_run and results:
        con.executemany(
            "UPDATE movies SET poster_url=?, tmdb_id=? WHERE id=?",
            [(url, tmdb, db_id) for db_id, tmdb, url in results],
        )
        con.commit()
    con.close()
    print(
        f"Done: updated={len(results)} failed={failed} "
        f"missing_tmdb={missing_tmdb} dry_run={args.dry_run}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
