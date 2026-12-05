from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backend.app.recommender import experiment
from evaluation.hybrid_report import METRICS_COLUMNS, METRICS_ROWS, REPORT_SECTIONS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate hybrid evaluation outputs")
    parser.add_argument("--out", type=Path, default=experiment.HYBRID_RESULTS_DIR)
    args = parser.parse_args(argv)

    if not experiment.PROCESSED_RATINGS.exists():
        print("[SKIP] processed ML-1M data not available")
        return 2
    out = Path(args.out)
    metrics_path = out / "metrics.csv"
    report_path = out / "report.md"
    if not metrics_path.exists() or not report_path.exists():
        print("[SKIP] evaluation outputs are not available yet")
        return 2

    metrics = pd.read_csv(metrics_path)
    if tuple(metrics.columns) != METRICS_COLUMNS:
        print(f"[FAIL] metrics columns {tuple(metrics.columns)} != {METRICS_COLUMNS}")
        return 1
    if set(metrics["model"]) != set(METRICS_ROWS):
        print("[FAIL] metrics model set does not match expected rows")
        return 1
    if metrics[["diversity", "novelty"]].isna().any().any():
        print("[FAIL] diversity/novelty contain NaN")
        return 1
    report = report_path.read_text(encoding="utf-8")
    for section in REPORT_SECTIONS:
        if f"## {section}" not in report:
            print(f"[FAIL] report missing section {section}")
            return 1
    config_path = experiment.ARTIFACTS_DIR / "config.json"
    if config_path.exists():
        run_id = json.loads(config_path.read_text(encoding="utf-8")).get("run_id")
        if run_id and set(metrics[experiment.RUN_ID_COLUMN].astype(str)) != {str(run_id)}:
            print("[FAIL] metrics run_id does not match config.json")
            return 1
    if not (out / "run_manifest.json").exists():
        print("[FAIL] run_manifest.json missing")
        return 1
    print("[PASS] evaluation outputs valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
