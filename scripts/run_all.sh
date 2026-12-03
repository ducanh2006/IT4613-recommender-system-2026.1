#!/usr/bin/env bash
# End-to-end pipeline: prepare -> tune beta -> evaluate.
# Idempotent by data hash; artifacts are cached under backend/artifacts/hybrid.
set -euo pipefail

python scripts/prepare_ml1m.py "$@"
python scripts/tune_beta.py
python scripts/run_hybrid_eval.py

echo "Hybrid pipeline complete. See results/hybrid/report.md"