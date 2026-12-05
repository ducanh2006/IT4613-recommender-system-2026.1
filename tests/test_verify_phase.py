from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_verify_phase_lists_all_phases():
    result = subprocess.run(
        [sys.executable, "scripts/verify_phase.py", "--list"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for phase in range(8):
        assert f"phase {phase}" in result.stdout


def test_scopes_file_is_valid_and_exact():
    scopes = json.loads(
        Path("docs/superpowers/verification/scopes.json").read_text(encoding="utf-8")
    )
    assert scopes["version"] == 1
    assert set(scopes["phases"]) == {str(i) for i in range(8)}
    assert "tests/**" in scopes["tests_allow"]
    assert "scripts/tune_beta.py" in scopes["phases"]["3"]["code"]
    assert scopes["phases"]["7"]["code"] == []
