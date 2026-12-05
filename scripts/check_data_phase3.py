from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from backend.app.recommender import experiment
from scripts.tune_beta import BETA_GRID_COLUMNS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate beta tuning outputs")
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument("--out", type=Path, default=experiment.TUNING_DIR)
    args = parser.parse_args(argv)

    if not experiment.PROCESSED_RATINGS.exists():
        print("[SKIP] processed ML-1M data not available")
        return 2
    grid_path = Path(args.out) / "beta_grid.csv"
    beta_path = Path(args.artifacts_dir) / "beta.json"
    config_path = Path(args.artifacts_dir) / "config.json"
    val_path = Path(args.artifacts_dir) / "val_scores.npz"
    if not all(path.exists() for path in (grid_path, beta_path, config_path, val_path)):
        print("[SKIP] tuning outputs are not available yet")
        return 2

    grid = pd.read_csv(grid_path)
    if tuple(grid.columns) != BETA_GRID_COLUMNS:
        print(f"[FAIL] beta_grid columns {tuple(grid.columns)} != {BETA_GRID_COLUMNS}")
        return 1
    if len(grid) != 66:
        print(f"[FAIL] beta_grid has {len(grid)} rows, expected 66")
        return 1
    beta = json.loads(beta_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_id = config.get("run_id")
    if not run_id:
        print("[FAIL] config.json missing run_id")
        return 1
    for name in ("beta.json", "beta_grid.csv"):
        pass
    if beta.get("run_id") != run_id:
        print("[FAIL] beta.json run_id does not match config.json")
        return 1
    if set(grid[experiment.RUN_ID_COLUMN].astype(str)) != {str(run_id)}:
        print("[FAIL] beta_grid run_id does not match config.json")
        return 1
    if config.get("split", {}).get("protocol") != "leave_one_out":
        print("[FAIL] config split protocol is not leave_one_out")
        return 1

    scores = np.load(val_path, allow_pickle=False)
    required = {
        "user_ids",
        "catalog",
        "mask",
        "cf",
        "seq",
        "cb",
        "has_cf",
        "has_seq",
        "has_cb",
        "kb_utility",
    }
    if not required <= set(scores.files):
        print(f"[FAIL] val_scores.npz missing {sorted(required - set(scores.files))}")
        return 1
    if scores["cf"].ndim != 2 or scores["cf"].shape != scores["mask"].shape:
        print("[FAIL] val_scores arrays have inconsistent shapes")
        return 1
    print(f"[PASS] tuning outputs valid (run={run_id}, grid_rows={len(grid)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
