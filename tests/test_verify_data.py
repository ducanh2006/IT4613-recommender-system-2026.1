from __future__ import annotations

import json
import subprocess
import sys


def test_verify_data_without_data_is_skip(tmp_path):
    out = tmp_path / "phase-7-pre.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/verify_data.py",
            "--out",
            str(out),
            "--processed-dir",
            str(tmp_path / "missing-processed"),
            "--results-dir",
            str(tmp_path / "missing-results"),
            "--artifacts-dir",
            str(tmp_path / "missing-artifacts"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text())
    assert payload["data_gate"] == "SKIP"
    assert payload["head_sha"]
    assert len(payload["checks"]) >= 6
    assert payload["checks_hash"]
    assert all(check["status"] == "SKIP" for check in payload["checks"])
