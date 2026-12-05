from __future__ import annotations

from scripts.run_hybrid_eval import ABLATIONS


def test_ablations_only_zero_one_weight():
    beta = (0.5, 0.3, 0.2)
    assert ABLATIONS["no_cf"](beta) == (0.0, 0.3, 0.2)
    assert ABLATIONS["no_seq"](beta) == (0.5, 0.0, 0.2)
    assert ABLATIONS["no_cb"](beta) == (0.5, 0.3, 0.0)
