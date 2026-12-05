from __future__ import annotations

import textwrap

from backend.app.recommender import experiment as _experiment  # noqa: F401
from scripts.check_private_access import check_paths


def _write(tmp_path, name, source):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def test_flags_nested_private_access(tmp_path):
    path = _write(
        tmp_path,
        "three_tier.py",
        """
        def f(self):
            return self.cf.trained_users, self.cf._scores(1, (2,))
        """,
    )
    violations = check_paths([path])
    assert len(violations) == 2


def test_flags_private_getattr(tmp_path):
    path = _write(
        tmp_path,
        "three_tier.py",
        """
        def f(self):
            return getattr(self.cf, "_scores")
        """,
    )
    assert len(check_paths([path])) == 1


def test_allows_self_and_external_private(tmp_path):
    path = _write(
        tmp_path,
        "three_tier.py",
        """
        import os
        import numpy as np

        class Service:
            _instance = None

        def f(self):
            self._model = 1
            os._exit(0)
            np._NoValue
            Service._instance
            return self._model
        """,
    )
    assert check_paths([path]) == []


def test_flags_models_importing_evaluation(tmp_path):
    path = _write(
        tmp_path,
        "backend/app/recommender/models/bad.py",
        """
        from evaluation.metrics import ndcg_at_k
        """,
    )
    assert len(check_paths([path])) == 1


def test_allows_importing_artifacts_module(tmp_path):
    path = _write(
        tmp_path,
        "backend/app/recommender/models/good.py",
        """
        from .artifacts import read_sidecar
        """,
    )
    assert check_paths([path]) == []
