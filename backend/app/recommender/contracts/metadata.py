from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Mapping


@dataclass(frozen=True)
class ItemMetadataTable:
    """Read-only item metadata used by the constraint filter and KB utility.

    ``years``/``genres``/``maturity`` are intrinsic to an item and may be
    ``None`` when unknown. ``vote_count``/``avg_rating`` are computed on the
    training split only (never on test) to avoid leakage into KB utility.
    """

    item_ids: tuple[Hashable, ...]
    years: Mapping[Hashable, int | None] = field(default_factory=dict)
    genres: Mapping[Hashable, frozenset[str]] = field(default_factory=dict)
    maturity: Mapping[Hashable, float | None] = field(default_factory=dict)
    vote_count: Mapping[Hashable, int] = field(default_factory=dict)
    avg_rating: Mapping[Hashable, float] = field(default_factory=dict)
    titles: Mapping[Hashable, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_ids", tuple(self.item_ids))
        if len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("ItemMetadataTable.item_ids contains duplicates")
        object.__setattr__(self, "_index", {item_id: idx for idx, item_id in enumerate(self.item_ids)})

    def __contains__(self, item_id: Hashable) -> bool:
        return item_id in self._index

    def __len__(self) -> int:
        return len(self.item_ids)

    def year(self, item_id: Hashable) -> int | None:
        return self.years.get(item_id)

    def genres_of(self, item_id: Hashable) -> frozenset[str]:
        return self.genres.get(item_id, frozenset())

    def maturity_of(self, item_id: Hashable) -> float | None:
        return self.maturity.get(item_id)

    def votes(self, item_id: Hashable) -> int:
        return int(self.vote_count.get(item_id, 0))

    def rating(self, item_id: Hashable) -> float:
        return float(self.avg_rating.get(item_id, 0.0))

    def title(self, item_id: Hashable) -> str:
        return self.titles.get(item_id, str(item_id))