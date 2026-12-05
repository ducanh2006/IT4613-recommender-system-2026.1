from __future__ import annotations

import subprocess
import sys


def test_importing_models_does_not_import_torch():
    code = (
        "import sys\n"
        "import backend.app.recommender.models\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_importing_api_does_not_import_torch():
    code = (
        "import sys\n"
        "import backend.app.main\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"

def test_importing_ml1m_adapter_and_importer_does_not_import_torch():
    code = (
        "import sys\n"
        "import backend.app.recommender.ml1m_app_service\n"
        "import database.import_ml1m_catalog\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
