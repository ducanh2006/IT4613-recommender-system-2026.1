from __future__ import annotations

COLD_THRESHOLD = 5


def select_path(n_train: int, threshold: int = COLD_THRESHOLD) -> str:
    """Tier 2 router: pick a scoring path from a user's train interaction count.

    ``0`` -> ``cold_kb`` (KB utility + popularity), ``1..threshold-1`` ->
    ``sparse_cb`` (content-based), ``>= threshold`` -> ``full`` (tier 3).
    """

    if n_train <= 0:
        return "cold_kb"
    if n_train < threshold:
        return "sparse_cb"
    return "full"