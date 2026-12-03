from __future__ import annotations

from typing import Mapping

import numpy as np

from ..models._base import min_max_normalize


def combine(
    scores: Mapping[str, np.ndarray],
    beta: Mapping[str, float],
) -> np.ndarray:
    """Weighted blend of per-module score vectors on one user's candidate set.

    Each module vector is min-max normalized across the candidate set, then
    combined with its ``beta`` weight. Modules absent from ``scores`` are
    dropped and the remaining weights are renormalized so they sum to 1. When
    every module is missing, a zero vector is returned.
    """

    if not scores:
        return np.zeros(0, dtype=float)

    reference = next(iter(scores.values()))
    combined = np.zeros(len(reference), dtype=float)
    total_weight = 0.0
    for name, values in scores.items():
        weight = float(beta.get(name, 0.0))
        if weight <= 0.0:
            continue
        normalized = min_max_normalize(np.asarray(values, dtype=float))
        combined += weight * normalized
        total_weight += weight

    if total_weight <= 0.0:
        return np.zeros(len(reference), dtype=float)
    return combined / total_weight