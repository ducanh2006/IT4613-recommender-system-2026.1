from __future__ import annotations

import math
from typing import Hashable, Iterable, Mapping

from ..contracts import (
    ItemMetadataTable,
    RecommendationConstraints,
    RecommendationRequest,
)


def cap_by_utility(
    candidates: Iterable[Hashable],
    utility: Mapping[Hashable, float] | None,
    max_candidates: int | None,
) -> tuple[Hashable, ...]:
    """Deterministic pre-rank cap shared by serving and offline checks."""

    items = tuple(candidates)
    if max_candidates is None:
        return items
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1 or None")

    def key(item: Hashable) -> tuple[float, str]:
        value = float(utility.get(item, float("-inf"))) if utility is not None else 0.0
        if math.isnan(value) or value == float("inf"):
            value = float("-inf")
        return (-value, str(item))

    return tuple(sorted(items, key=key)[:max_candidates])


def apply_constraints(
    candidate_ids: Iterable[Hashable],
    *,
    constraints: RecommendationConstraints | None,
    item_meta: ItemMetadataTable,
    seen_items: frozenset[Hashable] = frozenset(),
) -> tuple[tuple[Hashable, ...], dict[str, int]]:
    """Filter candidates by hard constraints, preserving input order.

    Seen items are always excluded, even when ``constraints`` is ``None``; a
    missing constraints object only means "no year/genre/maturity/vote filters".
    """

    rejection_counts = {
        "seen": 0,
        "year": 0,
        "genre_include": 0,
        "genre_exclude": 0,
        "maturity": 0,
        "vote_count": 0,
        "unknown_item": 0,
    }
    exclude_seen = True if constraints is None else constraints.exclude_seen

    survivors: list[Hashable] = []
    for item_id in candidate_ids:
        if item_id not in item_meta:
            rejection_counts["unknown_item"] += 1
            continue
        if exclude_seen and item_id in seen_items:
            rejection_counts["seen"] += 1
            continue
        if constraints is None:
            survivors.append(item_id)
            continue
        year = item_meta.year(item_id)
        if constraints.year_min is not None and (year is None or year < constraints.year_min):
            rejection_counts["year"] += 1
            continue
        if constraints.year_max is not None and (year is None or year > constraints.year_max):
            rejection_counts["year"] += 1
            continue
        genres = item_meta.genres_of(item_id)
        if constraints.genres_include and not constraints.genres_include.issubset(genres):
            rejection_counts["genre_include"] += 1
            continue
        if constraints.genres_exclude and constraints.genres_exclude.intersection(genres):
            rejection_counts["genre_exclude"] += 1
            continue
        if constraints.max_maturity is not None:
            maturity = item_meta.maturity_of(item_id)
            if maturity is None or not math.isfinite(float(maturity)) or maturity > constraints.max_maturity:
                rejection_counts["maturity"] += 1
                continue
        if constraints.min_vote_count > 0 and item_meta.votes(item_id) < constraints.min_vote_count:
            rejection_counts["vote_count"] += 1
            continue
        survivors.append(item_id)
    return tuple(survivors), rejection_counts


def cascade_candidates(
    request: RecommendationRequest,
    *,
    constraints: RecommendationConstraints | None,
    item_meta: ItemMetadataTable,
    seen_items: frozenset[Hashable] = frozenset(),
    max_candidates: int | None = 2000,
    utility: Mapping[Hashable, float] | None = None,
) -> tuple[tuple[Hashable, ...], dict[str, int]]:
    """Tier 1: apply hard constraints then optionally cap the candidate set."""

    base = (
        request.candidate_item_ids
        if request.candidate_item_ids is not None
        else item_meta.item_ids
    )
    candidates, rejection_counts = apply_constraints(
        base,
        constraints=constraints,
        item_meta=item_meta,
        seen_items=seen_items,
    )
    capped = cap_by_utility(candidates, utility, max_candidates)
    if len(capped) < len(candidates):
        rejection_counts["capped"] = len(candidates) - len(capped)
    return capped, rejection_counts
