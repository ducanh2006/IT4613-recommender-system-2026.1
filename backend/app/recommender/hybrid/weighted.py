from __future__ import annotations

from typing import Mapping

import numpy as np

from ..models._base import min_max_normalize


def combine(
    scores: Mapping[str, np.ndarray],
    beta: Mapping[str, float],
) -> np.ndarray | None:
    """Weighted blend of per-module score vectors on one user's candidate set.

    Each module vector is min-max normalized across the candidate set, then
    combined with its ``beta`` weight. Modules absent from ``scores`` are
    dropped and the remaining weights are renormalized. ``None`` means no
    module could score this user (or every present weight is zero); callers
    decide whether to fall back or skip the user.
    """

    if not scores:
        return None

    reference = next(iter(scores.values()))
    combined = np.zeros(len(reference), dtype=float)
    total_weight = 0.0
    for name, values in scores.items():
        weight = float(beta.get(name, 0.0))
        if weight <= 0.0:
            continue
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).any():
            continue
        combined += weight * min_max_normalize(array)
        total_weight += weight

    if total_weight <= 0.0:
        return None
    return combined / total_weight
