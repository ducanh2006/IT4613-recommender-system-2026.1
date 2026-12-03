from __future__ import annotations

from typing import Hashable, Iterable, Mapping

from ..contracts import (
    ItemMetadataTable,
    RecommendationConstraints,
    RecommendationRequest,
)


def apply_constraints(
    candidate_ids: Iterable[Hashable],
    *,
    constraints: RecommendationConstraints | None,
    item_meta: ItemMetadataTable,
    seen_items: frozenset[Hashable] = frozenset(),
) -> tuple[tuple[Hashable, ...], dict[str, int]]:
    """Filter ``candidate_ids`` by hard constraints, preserving input order.

    Returns the surviving ids plus a per-reason rejection count. The order of
    application is: seen -> year -> genre_include -> genre_exclude -> maturity
    -> vote_count. Items missing from ``item_meta`` are rejected as
    ``unknown_item``.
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
    if constraints is None:
        return tuple(candidate_ids), rejection_counts

    survivors: list[Hashable] = []
    for item_id in candidate_ids:
        if item_id not in item_meta:
            rejection_counts["unknown_item"] += 1
            continue
        if constraints.exclude_seen and item_id in seen_items:
            rejection_counts["seen"] += 1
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
            if maturity is None or maturity > constraints.max_maturity:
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
    max_candidates: int = 2000,
    utility: Mapping[Hashable, float] | None = None,
) -> tuple[tuple[Hashable, ...], dict[str, int]]:
    """Tier 1: apply hard constraints then cap the candidate set size."""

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
    if len(candidates) > max_candidates:
        if utility is not None:
            ordered = sorted(
                candidates,
                key=lambda item_id: (-float(utility.get(item_id, 0.0)), str(item_id)),
            )
        else:
            ordered = list(candidates)
        candidates = tuple(ordered[:max_candidates])
        rejection_counts["capped"] = rejection_counts.get("capped", 0) + 1
    return candidates, rejection_counts