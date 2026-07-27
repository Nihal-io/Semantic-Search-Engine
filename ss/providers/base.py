"""The pluggable retrieval interface.

Every retrieval backend -- CLIP scene matching, face identity, and anything added
later -- reduces to the same shape: take a parsed query, return photos ranked best
first. Fusion consumes only the ordering, never the raw score, so providers are
free to score on whatever scale suits them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..query import ParsedQuery


@dataclass(frozen=True)
class Hit:
    photo_id: int
    score: float


@runtime_checkable
class SearchProvider(Protocol):
    """A retrieval backend over one signal."""

    name: str

    def handles(self, query: ParsedQuery) -> bool:
        """Whether this provider has anything to contribute to ``query``.

        Lets fusion skip providers a query does not engage, instead of folding in
        an empty result and diluting the ranking.
        """
        ...

    def search(self, query: ParsedQuery, k: int) -> list[Hit]:
        """Photos ranked best-first. At most ``k`` results."""
        ...
