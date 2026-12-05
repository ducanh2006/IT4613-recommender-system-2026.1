from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backend.app.recommender import experiment
from scripts.coldstart import COLDSTART_COLUMNS, COLD_MODELS, COLD_KS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate cold-start cohort output")
    parser.add_argument("--out", type=Path, default=experiment.COLDSTART_CSV)
    args = parser.parse_args(argv)

    if not experiment.PROCESSED_RATINGS.exists():
        print("[SKIP] processed ML-1M data not available")
        return 2
    path = Path(args.out)
    if not path.exists():
        print("[SKIP] cold-start output is not available yet")
        return 2
    frame = pd.read_csv(path)
    if tuple(frame.columns) != COLDSTART_COLUMNS:
        print(f"[FAIL] columns {tuple(frame.columns)} != {COLDSTART_COLUMNS}")
        return 1
    if set(frame["k_history"].unique()) != set(COLD_KS):
        print("[FAIL] cold-start CSV does not contain the expected k values")
        return 1
    if not set(COLD_MODELS).issubset(set(frame["model"].unique())):
        print("[FAIL] cold-start CSV misses a base model or hybrid")
        return 1
    config_path = experiment.ARTIFACTS_DIR / "config.json"
    if config_path.exists():
        run_id = json.loads(config_path.read_text(encoding="utf-8")).get("run_id")
        if run_id and set(frame[experiment.RUN_ID_COLUMN].astype(str)) != {str(run_id)}:
            print("[FAIL] cold-start run_id does not match config.json")
            return 1
    print("[PASS] cold-start output valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
