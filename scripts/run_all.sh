#!/usr/bin/env bash
# End-to-end pipeline: prepare -> tune -> evaluate.
# Preserves serving artifacts unless --clean is explicitly confirmed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
fi
DATA_DIR="${ROOT}/data/ml-1m"
PROCESSED_DIR="${ROOT}/data/processed/ml-1m"
RESULTS_DIR="${ROOT}/results"
ARTIFACTS_DIR="${ROOT}/backend/artifacts/hybrid"
SKIP_COLDSTART=0
COLD_KS="0,1,3,4"
COLD_EPOCHS=15
CLEAN=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --processed-dir) PROCESSED_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
    --skip-coldstart) SKIP_COLDSTART=1; shift ;;
    --cold-ks) COLD_KS="$2"; shift 2 ;;
    --cold-epochs) COLD_EPOCHS="$2"; shift 2 ;;
    --clean) CLEAN=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

absolute() { "$PYTHON" - "$1" "$ROOT" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1]).expanduser()
root = pathlib.Path(sys.argv[2]).resolve()
path = path if path.is_absolute() else root / path
print(path.resolve())
PY
}

DATA_DIR="$(absolute "$DATA_DIR")"
PROCESSED_DIR="$(absolute "$PROCESSED_DIR")"
RESULTS_DIR="$(absolute "$RESULTS_DIR")"
ARTIFACTS_DIR="$(absolute "$ARTIFACTS_DIR")"

for path in "$DATA_DIR" "$PROCESSED_DIR" "$RESULTS_DIR" "$ARTIFACTS_DIR"; do
  case "$path" in
    "$ROOT"/*) ;;
    *) echo "refusing path outside repo: $path" >&2; exit 2 ;;
  esac
done

if [[ "$CLEAN" == "1" ]]; then
  nonempty=0
  [[ -d "$RESULTS_DIR/tuning" && -n "$(ls -A "$RESULTS_DIR/tuning" 2>/dev/null)" ]] && nonempty=1
  [[ -d "$RESULTS_DIR/hybrid" && -n "$(ls -A "$RESULTS_DIR/hybrid" 2>/dev/null)" ]] && nonempty=1
  [[ -d "$ARTIFACTS_DIR" && -n "$(ls -A "$ARTIFACTS_DIR" 2>/dev/null)" ]] && nonempty=1
  if [[ "$nonempty" == "1" && "$FORCE" != "1" && "${RECSYS_CONFIRM_CLEAN:-0}" != "1" ]]; then
    if [[ -t 0 ]]; then
      read -r -p "Delete existing results/artifacts under $RESULTS_DIR and $ARTIFACTS_DIR? [y/N] " answer
      [[ "$answer" == "y" || "$answer" == "Y" ]] || { echo "aborted"; exit 1; }
    else
      echo "refusing to clean non-empty dirs without --force or RECSYS_CONFIRM_CLEAN=1" >&2
      exit 2
    fi
  fi
  rm -rf "$RESULTS_DIR/tuning" "$RESULTS_DIR/hybrid" "$ARTIFACTS_DIR"
fi

mkdir -p "$RESULTS_DIR/tuning" "$RESULTS_DIR/hybrid" "$ARTIFACTS_DIR"
export RECSYS_RESULTS_DIR="$RESULTS_DIR"
export RECSYS_ARTIFACTS_DIR="$ARTIFACTS_DIR"
export RECSYS_PROCESSED_DIR="$PROCESSED_DIR"

"$PYTHON" "${ROOT}/scripts/prepare_ml1m.py" --data-dir "$DATA_DIR" --processed-dir "$PROCESSED_DIR"
"$PYTHON" "${ROOT}/scripts/tune_beta.py" \
  --data-dir "$DATA_DIR" --processed-dir "$PROCESSED_DIR" \
  --artifacts-dir "$ARTIFACTS_DIR" --out "$RESULTS_DIR/tuning"

eval_args=(
  --data-dir "$DATA_DIR" --processed-dir "$PROCESSED_DIR"
  --artifacts-dir "$ARTIFACTS_DIR" --out "$RESULTS_DIR/hybrid"
  --cold-ks "$COLD_KS" --cold-epochs "$COLD_EPOCHS"
)
if [[ "$SKIP_COLDSTART" == "1" ]]; then
  eval_args+=(--skip-coldstart)
fi
"$PYTHON" "${ROOT}/scripts/run_hybrid_eval.py" "${eval_args[@]}"

echo "Pipeline complete. See ${RESULTS_DIR}/hybrid/report.md"
