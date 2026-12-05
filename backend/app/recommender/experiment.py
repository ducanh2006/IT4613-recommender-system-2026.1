"""Single source of truth for paths and split parameters.

Every offline script and the serving seam import these constants instead of
inventing their own relative paths. ``RECSYS_RESULTS_DIR`` and
``RECSYS_ARTIFACTS_DIR`` can point a run at an isolated directory (used by the
Phase 7 verification gate so serving artifacts are never overwritten).

The split parameters mirror ``evaluation.splits.build_split`` at the pre-fix
baseline (``d609203``). ``tests/test_experiment.py`` compares them against a
golden split fingerprint so a silent change cannot invalidate every hash.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[3]


def _env_dir(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


PROCESSED_DIR = _env_dir("RECSYS_PROCESSED_DIR", REPO_ROOT / "data/processed/ml-1m")
RESULTS_DIR = _env_dir("RECSYS_RESULTS_DIR", REPO_ROOT / "results")
ARTIFACTS_DIR = _env_dir("RECSYS_ARTIFACTS_DIR", REPO_ROOT / "backend/artifacts/hybrid")

TUNING_DIR = RESULTS_DIR / "tuning"
HYBRID_RESULTS_DIR = RESULTS_DIR / "hybrid"
VERIFICATION_DIR = REPO_ROOT / "docs/superpowers/verification"

BETA_GRID_TUNING = TUNING_DIR / "beta_grid.csv"
BETA_GRID = HYBRID_RESULTS_DIR / "beta_grid.csv"
COLDSTART_CSV = HYBRID_RESULTS_DIR / "coldstart_cohorts.csv"
METRICS_CSV = HYBRID_RESULTS_DIR / "metrics.csv"
REPORT_MD = HYBRID_RESULTS_DIR / "report.md"
RUN_CONFIG_JSON = HYBRID_RESULTS_DIR / "run_config.json"
RUN_MANIFEST_JSON = HYBRID_RESULTS_DIR / "run_manifest.json"

PROCESSED_RATINGS = PROCESSED_DIR / "ratings.csv"
PROCESSED_MOVIES = PROCESSED_DIR / "movies.csv"
PROCESSED_USERS = PROCESSED_DIR / "users.csv"
PROCESSED_FEATURES = PROCESSED_DIR / "item_features.npz"
PROCESSED_FEATURE_NAMES = PROCESSED_DIR / "feature_names.json"
PROCESSED_MANIFEST = PROCESSED_DIR / "manifest.json"
GENOME_COVERAGE_JSON = PROCESSED_DIR / "genome_coverage.json"

SPLIT_KWARGS: dict[str, object] = {
    "protocol": "leave_one_out",
    "min_user_ratings": 5,
    "min_item_ratings": 5,
    "seed": 42,
    "cold_user_ratio": 0.0,
}

RUN_ID_COLUMN = "run_id"


def split_kwargs() -> dict[str, object]:
    """Return a copy so callers cannot mutate the shared configuration."""

    return dict(SPLIT_KWARGS)


def new_run_id() -> str:
    """Timestamp + short random suffix, safe for two runs in the same second."""

    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}-{uuid4().hex[:8]}"
