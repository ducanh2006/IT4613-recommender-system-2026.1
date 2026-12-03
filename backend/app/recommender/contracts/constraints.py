from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RecommendationConstraints:
    """Hard filters applied by the cascade tier before any scoring model runs.

    The dataclass is immutable; callers build a new instance per request. All
    fields are optional so an empty instance means "no constraints".
    """

    year_min: int | None = None
    year_max: int | None = None
    genres_include: frozenset[str] = field(default_factory=frozenset)
    genres_exclude: frozenset[str] = field(default_factory=frozenset)
    max_maturity: float | None = None
    min_vote_count: int = 0
    exclude_seen: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "genres_include", frozenset(self.genres_include))
        object.__setattr__(self, "genres_exclude", frozenset(self.genres_exclude))
        if self.year_min is not None and self.year_max is not None:
            if self.year_min > self.year_max:
                raise ValueError("year_min must be <= year_max")
        if self.max_maturity is not None and not 0.0 <= float(self.max_maturity) <= 1.0:
            raise ValueError("max_maturity must be within [0, 1]")
        if self.min_vote_count < 0:
            raise ValueError("min_vote_count must be >= 0")

    def is_empty(self) -> bool:
        return (
            self.year_min is None
            and self.year_max is None
            and not self.genres_include
            and not self.genres_exclude
            and self.max_maturity is None
            and self.min_vote_count == 0
            and not self.exclude_seen
        )