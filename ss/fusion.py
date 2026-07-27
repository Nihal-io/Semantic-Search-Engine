"""Reciprocal rank fusion over independently-ranked provider results.

RRF combines rankings without ever comparing raw scores across providers, which
matters here because CLIP cosine similarities (~0.2-0.35 for a good text match)
and Facenet512 cosine similarities (~0.6-0.9 for the same person) live on
completely different scales. Normalising them against each other would be
guesswork; rank position is directly comparable.

    RRF(d) = sum over providers p of  w_p / (k + rank_p(d))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .providers.base import Hit


@dataclass(frozen=True)
class FusedHit:
    photo_id: int
    score: float
    # Per-provider rank (1-based) for anything that ranked this photo. Surfaced to
    # the UI so a result can explain which signal actually put it there.
    ranks: dict[str, int]


def reciprocal_rank_fusion(
    results: Mapping[str, Sequence[Hit]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Fuse ``{provider_name: ranked_hits}`` into one ranking.

    Providers that returned nothing contribute nothing -- a scene-only query is
    not penalised by an empty face list, since a provider that never ranks a
    document simply omits its term from that document's sum.
    """
    weights = weights or {}
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}

    for provider, hits in results.items():
        weight = weights.get(provider, 1.0)
        if weight == 0:
            continue
        for position, hit in enumerate(hits, start=1):
            scores[hit.photo_id] = scores.get(hit.photo_id, 0.0) + weight / (
                k + position
            )
            ranks.setdefault(hit.photo_id, {})[provider] = position

    fused = [
        FusedHit(photo_id=pid, score=score, ranks=ranks[pid])
        for pid, score in scores.items()
    ]
    # Tie-break on photo id so equal scores produce a stable, reproducible order.
    fused.sort(key=lambda h: (-h.score, h.photo_id))
    return fused[:limit] if limit else fused
