"""Phase gate runner for the hybrid remediation.

Only the standard library is imported at module load: project code is invoked
through subprocesses so this script can exist before later phases do.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPES_PATH = "docs/superpowers/verification/scopes.json"
CHANGELOG = "CHANGELOG.md"
SCHEMA_PHASE_RE = re.compile(r"^### Phase (\d+)")
STATUS_RE = re.compile(r"^\*\*Status:\*\*\s*(.+)$")
FIELD_RE = re.compile(r"^\*\*([^*]+):\*\*\s*(.*)$")


def _run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=merged)


def _git(*args: str) -> subprocess.CompletedProcess:
    return _run(["git", *args])


def _load_json_from_git(rev: str, path: str) -> dict:
    result = _git("show", f"{rev}:{path}")
    if result.returncode != 0:
        raise SystemExit(f"Cannot read {path} at {rev}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _load_scopes(base: str, phase: int) -> dict:
    if phase == 0:
        local = REPO_ROOT / SCOPES_PATH
        if local.exists():
            return json.loads(local.read_text(encoding="utf-8"))
    try:
        return _load_json_from_git(base, SCOPES_PATH)
    except SystemExit:
        local = REPO_ROOT / SCOPES_PATH
        if local.exists():
            return json.loads(local.read_text(encoding="utf-8"))
        raise


def _phase_scope(scopes: dict, phase: int) -> dict:
    entry = scopes.get("phases", {}).get(str(phase))
    if entry is None:
        raise SystemExit(f"Phase {phase} is not declared in {SCOPES_PATH}")
    return entry


def _matches(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/**"):
            if path == pattern[:-3] or path.startswith(pattern[:-3] + "/"):
                return True
        elif fnmatch.fnmatch(path, pattern):
            return True
    return False


def _allowed_paths(scopes: dict, phase_scope: dict) -> tuple[list[str], list[str]]:
    code = list(phase_scope.get("code", [])) + list(scopes.get("tests_allow", []))
    docs = list(scopes.get("docs_allow", []))
    return code, docs


def _git_status_paths() -> list[str]:
    changed = _run(["git", "diff", "--name-only", "HEAD"]).stdout.splitlines()
    staged = _run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines()
    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"]).stdout.splitlines()
    return sorted({line.strip() for line in changed + staged + untracked if line.strip()})


def _check_worktree_scope(scopes: dict, phase: int) -> list[str]:
    code, docs = _allowed_paths(scopes, _phase_scope(scopes, phase))
    errors = []
    for path in _git_status_paths():
        if _matches(path, code) or _matches(path, docs):
            continue
        errors.append(f"out-of-scope working-tree path: {path}")
    return errors


def _check_commit_scope(scopes: dict, phase: int, base: str, code_sha: str) -> list[str]:
    code, _ = _allowed_paths(scopes, _phase_scope(scopes, phase))
    result = _run(["git", "diff", "--name-only", f"{base}..{code_sha}"])
    if result.returncode != 0:
        return [f"cannot diff {base}..{code_sha}: {result.stderr.strip()}"]
    errors = []
    for path in result.stdout.splitlines():
        if path.strip() and not _matches(path.strip(), code):
            errors.append(f"out-of-scope code commit path: {path.strip()}")
    return errors


def _check_docs_scope(scopes: dict, code_sha: str, docs_sha: str) -> list[str]:
    _, docs = _allowed_paths(scopes, {"code": []})
    result = _run(["git", "diff", "--name-only", f"{code_sha}..{docs_sha}"])
    if result.returncode != 0:
        return [f"cannot diff {code_sha}..{docs_sha}: {result.stderr.strip()}"]
    errors = []
    for path in result.stdout.splitlines():
        if path.strip() and not _matches(path.strip(), docs):
            errors.append(f"out-of-scope docs commit path: {path.strip()}")
    return errors


def _code_paths(scopes: dict, phase: int) -> list[Path]:
    code, _ = _allowed_paths(scopes, _phase_scope(scopes, phase))
    paths: list[Path] = []
    for pattern in code:
        if pattern.endswith("/**"):
            root = REPO_ROOT / pattern[:-3]
            if root.exists():
                paths.extend(sorted(p for p in root.rglob("*") if p.is_file()))
        else:
            path = REPO_ROOT / pattern
            if path.exists() and path.is_file():
                paths.append(path)
    return sorted(set(paths))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _code_scope_manifest(scopes: dict, phase: int) -> dict[str, str]:
    return {
        str(path.relative_to(REPO_ROOT)): _hash_file(path)
        for path in _code_paths(scopes, phase)
    }


def _code_scope_hash(manifest: dict[str, str]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_tests() -> tuple[list[str], dict]:
    errors: list[str] = []
    compile_result = _run(
        [sys.executable, "-m", "compileall", "-q", "backend", "evaluation", "scripts", "tests"]
    )
    if compile_result.returncode != 0:
        errors.append(f"compileall failed:\n{compile_result.stderr[-2000:]}")
    collect = _run([sys.executable, "-m", "pytest", "--collect-only", "-q"])
    if collect.returncode != 0:
        errors.append(f"pytest --collect-only failed:\n{collect.stderr[-2000:]}")
    result = _run([sys.executable, "-m", "pytest", "-q", "-rs"])
    output = result.stdout + result.stderr
    if result.returncode != 0:
        errors.append(f"pytest failed:\n{output[-4000:]}")
    count_match = re.search(r"(\d+)\s+passed", output)
    collected = int(count_match.group(1)) if count_match else 0
    if "SKIPPED" in output or "XFAIL" in output or "xfail" in output:
        errors.append("skipped/xfail tests are not allowed in a gate run")
    return errors, {"test_count": collected}


def _run_static(scopes: dict, phase: int) -> list[str]:
    errors: list[str] = []
    targets = [
        REPO_ROOT / "backend/app/recommender/hybrid/three_tier.py",
        REPO_ROOT / "backend/app/recommender/hybrid_service.py",
        REPO_ROOT / "scripts/tune_beta.py",
        REPO_ROOT / "scripts/coldstart.py",
        REPO_ROOT / "scripts/run_hybrid_eval.py",
        REPO_ROOT / "backend/app/recommender/models/artifacts.py",
    ]
    existing = [str(path) for path in targets if path.exists()]
    if phase >= 2 and existing:
        result = _run([sys.executable, "scripts/check_private_access.py", "--paths", *existing])
        if result.returncode != 0:
            errors.append("private access check failed:\n" + result.stdout)
    main = _run(
        [
            sys.executable,
            "-c",
            "import sys; import backend.app.main; assert 'torch' not in sys.modules",
        ]
    )
    if main.returncode != 0:
        errors.append("backend.app.main imports torch or fails to import:\n" + main.stderr[-2000:])
    runner_diff = _run(["git", "diff", "--exit-code", "d609203", "--", "evaluation/runner.py"])
    if runner_diff.returncode != 0:
        errors.append("evaluation/runner.py differs from d609203")
    return errors


def _data_flags() -> tuple[bool, bool]:
    data_present = (REPO_ROOT / "data/processed/ml-1m/ratings.csv").exists() or (
        REPO_ROOT / "data/ml-1m/ratings.dat"
    ).exists()
    artifacts_present = (REPO_ROOT / "backend/artifacts/hybrid/config.json").exists()
    return data_present, artifacts_present


def _run_data(scopes: dict, phase: int, results_dir: Path, artifacts_dir: Path) -> tuple[list[str], str]:
    scope = _phase_scope(scopes, phase)
    data_present, artifacts_present = _data_flags()
    if not data_present and phase != 2:
        return [], "SKIP"
    env = {
        "RECSYS_RESULTS_DIR": str(results_dir),
        "RECSYS_ARTIFACTS_DIR": str(artifacts_dir),
    }
    run_spec = scope.get("data_run")
    if run_spec:
        cmd = [part.format(results_dir=results_dir, artifacts_dir=artifacts_dir) for part in run_spec]
        result = _run(cmd, env=env)
        if result.returncode != 0:
            return [f"data run failed: {' '.join(cmd)}\n{result.stdout[-3000:]}{result.stderr[-3000:]}"], "FAIL"
    check_spec = scope.get("data_check")
    if check_spec:
        cmd = [part.format(results_dir=results_dir, artifacts_dir=artifacts_dir) for part in check_spec]
        result = _run(cmd, env=env)
        if result.returncode == 2:
            return [], "SKIP"
        if result.returncode != 0:
            return [f"data check failed: {' '.join(cmd)}\n{result.stdout[-3000:]}{result.stderr[-3000:]}"], "FAIL"
    if phase == 2 and not artifacts_present:
        return [], "SKIP"
    return [], "PASS"


def _phase_section(markdown: str, phase: int) -> str:
    lines = markdown.splitlines()
    start = None
    for index, line in enumerate(lines):
        match = re.match(r"^### Phase (\d+)\b", line)
        if match and int(match.group(1)) == phase:
            start = index
            break
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("### Phase ") or lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start:end])


def _field(section: str, name: str) -> str:
    match = re.search(rf"^\*\*{re.escape(name)}:\*\*\s*(.*)$", section, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _check_changelog(markdown: str, phase: int, code_sha: str | None, verified_at: str | None) -> list[str]:
    section = _phase_section(markdown, phase)
    if not section:
        return [f"CHANGELOG missing Phase {phase} section"]
    errors = []
    status = _field(section, "Status")
    if status not in {"pending-review", "done-code", "done-data"}:
        errors.append(f"Phase {phase} status is {status!r}")
    if code_sha is not None:
        recorded = _field(section, "Code commit").strip("`")
        if recorded != code_sha:
            errors.append(f"Phase {phase} Code commit {recorded!r} != {code_sha}")
    if verified_at is not None:
        recorded = _field(section, "Verified at").strip("`")
        if recorded != verified_at:
            errors.append(f"Phase {phase} Verified at {recorded!r} != {verified_at}")
    if not _field(section, "Reviewer"):
        errors.append(f"Phase {phase} missing Reviewer")
    if not _field(section, "Review"):
        errors.append(f"Phase {phase} missing Review")
    return errors


def _write_evidence(name: str, payload: dict, no_evidence: bool) -> Path | None:
    if no_evidence:
        return None
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    directory = REPO_ROOT / "docs/superpowers/verification" / day
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _git_head() -> str:
    return _git("rev-parse", "HEAD").stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    result = _run(["git", "merge-base", "--is-ancestor", ancestor, descendant])
    return result.returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a phase gate for the hybrid remediation")
    parser.add_argument("--phase", type=int, choices=range(0, 8))
    parser.add_argument("--stage", choices=("pre", "post", "final"))
    parser.add_argument("--base")
    parser.add_argument("--code-sha")
    parser.add_argument("--verified-at")
    parser.add_argument("--docs-sha")
    parser.add_argument("--with-data", action="store_true")
    parser.add_argument("--strict-data", action="store_true")
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        scopes = json.loads((REPO_ROOT / SCOPES_PATH).read_text(encoding="utf-8"))
        for phase, entry in sorted(scopes["phases"].items(), key=lambda item: int(item[0])):
            print(f"phase {phase}: code={len(entry.get('code', []))} data_check={entry.get('data_check')}")
        return 0
    if args.phase is None or args.stage is None:
        parser.error("--phase and --stage are required unless --list is used")

    base = args.base or _git_head()
    scopes = _load_scopes(base, args.phase)
    errors: list[str] = []
    details: dict = {"phase": args.phase, "stage": args.stage, "base": base}
    results_dir = Path(os.environ.get("RECSYS_RESULTS_DIR", REPO_ROOT / "results")).resolve()
    artifacts_dir = Path(
        os.environ.get("RECSYS_ARTIFACTS_DIR", REPO_ROOT / "backend/artifacts/hybrid")
    ).resolve()

    if args.stage == "pre":
        if args.phase != 0:
            if not _is_ancestor(base, "HEAD"):
                errors.append(f"base {base} is not an ancestor of HEAD")
        errors.extend(_check_worktree_scope(scopes, args.phase))
        manifest = _code_scope_manifest(scopes, args.phase)
        details["code_scope_hash"] = _code_scope_hash(manifest)
        details["files"] = len(manifest)
        test_errors, test_details = _run_tests()
        errors.extend(test_errors)
        details.update(test_details)
        errors.extend(_run_static(scopes, args.phase))
        if args.with_data:
            data_errors, data_status = _run_data(scopes, args.phase, results_dir, artifacts_dir)
            errors.extend(data_errors)
            details["data_status"] = data_status
        if args.phase == 7:
            json_path = REPO_ROOT / "docs/superpowers/verification/phase-7-pre.json"
            data_present, _ = _data_flags()
            if args.with_data and data_present:
                run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                results_dir = REPO_ROOT / "results" / f"phase7-{run_stamp}"
                artifacts_dir = REPO_ROOT / "backend/artifacts" / f"hybrid-phase7-{run_stamp}"
                run_cmd = [
                    "bash",
                    "scripts/run_all.sh",
                    "--clean",
                    "--force",
                    "--results-dir",
                    str(results_dir),
                    "--artifacts-dir",
                    str(artifacts_dir),
                ]
                run_result = _run(run_cmd)
                if run_result.returncode != 0:
                    errors.append(
                        "phase 7 pipeline failed:\n"
                        + run_result.stdout[-4000:]
                        + run_result.stderr[-4000:]
                    )
            verify_cmd = [
                sys.executable,
                "scripts/verify_data.py",
                "--out",
                str(json_path),
                "--results-dir",
                str(results_dir),
                "--artifacts-dir",
                str(artifacts_dir),
            ]
            env = {
                "RECSYS_RESULTS_DIR": str(results_dir),
                "RECSYS_ARTIFACTS_DIR": str(artifacts_dir),
                "RECSYS_PROCESSED_DIR": os.environ.get(
                    "RECSYS_PROCESSED_DIR", str(REPO_ROOT / "data/processed/ml-1m")
                ),
            }
            result = _run(verify_cmd, env=env)
            if result.returncode not in (0, 2):
                errors.append("verify_data failed:\n" + result.stdout[-3000:] + result.stderr[-3000:])
        evidence = _write_evidence(
            f"phase-{args.phase}-pre.md",
            {"errors": errors, **details},
            args.no_evidence,
        )
    elif args.stage == "post":
        if args.phase == 7:
            if not args.verified_at:
                errors.append("--verified-at is required for phase 7 post")
            else:
                section = _phase_section(
                    (REPO_ROOT / CHANGELOG).read_text(encoding="utf-8"), 7
                )
                errors.extend(_check_changelog(_phase_section((REPO_ROOT / CHANGELOG).read_text(encoding="utf-8"), 7), 7, None, args.verified_at))
        else:
            if not args.code_sha:
                errors.append("--code-sha is required for post")
            else:
                errors.extend(_check_commit_scope(scopes, args.phase, base, args.code_sha))
                errors.extend(
                    _check_changelog(
                        (REPO_ROOT / CHANGELOG).read_text(encoding="utf-8"),
                        args.phase,
                        args.code_sha,
                        None,
                    )
                )
        errors.extend(_check_worktree_scope(scopes, args.phase))
        errors.extend(_run_static(scopes, args.phase))
        if args.code_sha:
            manifest = _code_scope_manifest(scopes, args.phase)
            details["code_scope_hash"] = _code_scope_hash(manifest)
        evidence = _write_evidence(
            f"phase-{args.phase}-post.md",
            {"errors": errors, **details},
            args.no_evidence,
        )
    else:
        if not args.docs_sha:
            errors.append("--docs-sha is required for final")
        else:
            docs_sha = args.docs_sha
            changelog = _run(["git", "show", f"{docs_sha}:{CHANGELOG}"])
            if changelog.returncode != 0:
                errors.append("cannot read CHANGELOG at DOCS_SHA")
                markdown = ""
            else:
                markdown = changelog.stdout
            verified_at = args.verified_at or _git("rev-parse", f"{docs_sha}^").stdout.strip()
            section = _phase_section(markdown, args.phase)
            errors.extend(_check_changelog(markdown, args.phase, args.code_sha, verified_at if args.phase == 7 else None))
            status = _field(section, "Status")
            if args.phase == 7:
                json_result = _run(["git", "show", f"{docs_sha}:docs/superpowers/verification/phase-7-pre.json"])
                if json_result.returncode != 0:
                    errors.append("phase-7-pre.json missing from docs commit")
                else:
                    payload = json.loads(json_result.stdout)
                    head_sha = payload.get("head_sha")
                    if head_sha != verified_at:
                        errors.append(f"JSON head_sha {head_sha!r} != Verified at {verified_at!r}")
                    if not _is_ancestor(verified_at, docs_sha):
                        errors.append("Verified at is not an ancestor of docs commit")
                    checks_hash = payload.get("checks_hash")
                    if checks_hash and checks_hash not in markdown:
                        errors.append("checks_hash not present in CHANGELOG")
                    if args.strict_data and payload.get("data_gate") != "PASS":
                        errors.append("--strict-data requires data_gate=PASS")
                    data_gate = payload.get("data_gate")
                    if data_gate == "PASS" and status != "done-data":
                        errors.append("data_gate=PASS but status is not done-data")
                    if data_gate in {"SKIP", "FAIL"} and status != "done-code":
                        errors.append(f"data_gate={data_gate} but status is not done-code")
                    if data_gate == "FAIL":
                        checks = payload.get("checks", [])
                        failed = {c.get("id") for c in checks if c.get("status") == "FAIL"}
                        if failed != {"genome_coverage"}:
                            errors.append(f"FAIL allowed only for genome_coverage, got {sorted(failed)}")
        evidence = _write_evidence(
            f"phase-{args.phase}-final.md",
            {"errors": errors, **details},
            True,
        )

    for error in errors:
        print(f"[FAIL] {error}")
    if not errors:
        print(f"[PASS] phase {args.phase} {args.stage}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
