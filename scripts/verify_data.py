from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.recommender import experiment
from backend.app.recommender.hashing import canonical_json, hash_file

CHECK_SCRIPTS = {
    "processed_schema": "scripts/check_data_phase1.py",
    "artifacts": "scripts/check_data_phase2.py",
    "beta_grid": "scripts/check_data_phase3.py",
    "coldstart": "scripts/check_data_phase4.py",
    "metrics_report": "scripts/check_data_phase5.py",
    "service_smoke": "scripts/check_data_phase6.py",
}


def _run(cmd: list[str], env: dict[str, str]) -> int:
    merged = {**os.environ, **env}
    result = subprocess.run(cmd, cwd=experiment.REPO_ROOT, capture_output=True, text=True, env=merged)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=experiment.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _checks_hash(checks: list[dict]) -> str:
    return hashlib.sha256(canonical_json(checks).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate all data/artifact outputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=experiment.RESULTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=experiment.ARTIFACTS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=experiment.PROCESSED_DIR)
    args = parser.parse_args(argv)
    env = {
        "RECSYS_RESULTS_DIR": str(Path(args.results_dir).resolve()),
        "RECSYS_ARTIFACTS_DIR": str(Path(args.artifacts_dir).resolve()),
        "RECSYS_PROCESSED_DIR": str(Path(args.processed_dir).resolve()),
    }
    head_sha = _git_head()
    config_path = Path(args.artifacts_dir) / "config.json"
    config = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    coverage = {}
    coverage_path = Path(args.processed_dir) / "genome_coverage.json"
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))

    checks: list[dict] = []
    data_present = (Path(args.processed_dir) / "ratings.csv").exists()
    for check_id, script in CHECK_SCRIPTS.items():
        if not data_present:
            checks.append({"id": check_id, "status": "SKIP", "detail": "no processed data"})
            continue
        code = _run([sys.executable, script], env=env)
        status = "PASS" if code == 0 else ("SKIP" if code == 2 else "FAIL")
        checks.append({"id": check_id, "status": status, "exit_code": code})

    config_git_commit = config.get("git_commit")
    if data_present:
        if not config_git_commit or config_git_commit != head_sha:
            checks.append(
                {
                    "id": "commit_binding",
                    "status": "FAIL",
                    "detail": f"config git_commit={config_git_commit!r} head={head_sha!r}",
                }
            )
        else:
            checks.append({"id": "commit_binding", "status": "PASS"})
        manifest_path = Path(args.results_dir) / "hybrid" / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_ok = manifest.get("run_id") == config.get("run_id")
            for file_path, expected_hash in manifest.get("files", {}).items():
                path = Path(file_path)
                if not path.exists() or hash_file(path) != expected_hash:
                    manifest_ok = False
                    break
            checks.append(
                {
                    "id": "run_manifest",
                    "status": "PASS" if manifest_ok else "FAIL",
                    "detail": f"run_id={manifest.get('run_id')!r}",
                }
            )
        else:
            checks.append({"id": "run_manifest", "status": "FAIL", "detail": "missing"})
        scopes_path = experiment.VERIFICATION_DIR / "scopes.json"
        if scopes_path.exists() and config.get("scopes_hash"):
            scopes_hash = hashlib.sha256(scopes_path.read_bytes()).hexdigest()
            checks.append(
                {
                    "id": "scope_binding",
                    "status": "PASS" if scopes_hash == config["scopes_hash"] else "FAIL",
                }
            )

    if not data_present:
        data_gate = "SKIP"
    elif any(check["status"] in {"FAIL", "SKIP"} for check in checks):
        data_gate = "FAIL"
    else:
        data_gate = "PASS"

    known_gap = None
    non_pass = {check["id"] for check in checks if check["status"] != "PASS"}
    if non_pass == {"processed_schema"} and coverage.get("coverage_ratio", 0.0) < 0.6:
        known_gap = "genome_coverage"

    payload = {
        "head_sha": head_sha,
        "config_git_commit": config_git_commit,
        "run_id": config.get("run_id"),
        "genome_coverage": coverage.get("coverage_ratio"),
        "data_gate": data_gate,
        "known_gap": known_gap,
        "checks": checks,
        "checks_hash": _checks_hash(checks),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"data_gate={data_gate} checks_hash={payload['checks_hash']}")
    return 0 if data_gate in {"PASS", "SKIP"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
