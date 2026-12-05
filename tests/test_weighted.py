from __future__ import annotations

import numpy as np

from backend.app.recommender.hybrid.weighted import combine


def test_combine_returns_none_without_modules():
    assert combine({}, {"cf": 1.0}) is None


def test_combine_renormalizes_present_modules():
    combined = combine({"cf": np.array([0.0, 1.0])}, {"cf": 0.2, "seq": 0.8})
    assert np.allclose(combined, [0.0, 1.0])


def test_combine_ignores_all_nan_module():
    combined = combine(
        {"cf": np.array([np.nan, np.nan]), "cb": np.array([0.0, 1.0])},
        {"cf": 0.9, "cb": 0.1},
    )
    assert np.allclose(combined, [0.0, 1.0])


def test_combine_puts_unknown_items_at_bottom():
    combined = combine({"cf": np.array([-6.0, -5.0, -4.0, np.nan])}, {"cf": 1.0})
    assert combined[-1] == 0.0
    assert combined[2] == 1.0
    assert combined[-1] < combined[1]


def test_combine_zero_variance_keeps_nan_at_zero():
    combined = combine({"cf": np.array([0.5, 0.5, np.nan])}, {"cf": 1.0})
    assert np.allclose(combined, [1.0, 1.0, 0.0])
