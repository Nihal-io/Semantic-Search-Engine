"""Scene retrieval: CLIP text embedding against stored image embeddings."""

from __future__ import annotations

import numpy as np

from ..catalog import Catalog
from ..query import ParsedQuery
from ..store import NumpyStore
from .base import Hit


class SceneProvider:
    """Ranks photos by CLIP similarity to the scene text.

    The text encoder is only touched when a query actually has scene content, so
    a pure face lookup never pays for a forward pass.
    """

    name = "scene"

    def __init__(self, store: NumpyStore, catalog: Catalog, encoder):
        self.store = store
        self.catalog = catalog
        self.encoder = encoder

    def handles(self, query: ParsedQuery) -> bool:
        return query.has_scene

    def search(self, query: ParsedQuery, k: int) -> list[Hit]:
        if not self.handles(query) or self.store.rows == 0:
            return []

        text_vec = self.encoder.encode_text(query.scene)
        sims = self.store.similarities(text_vec)
        if sims.size == 0:
            return []

        row_to_photo = self.catalog.rows_to_photo_ids()
        if not row_to_photo:
            return []

        # Rows can outnumber live photos when files have been deleted, so pull a
        # wider slice than k and drop rows with no live photo behind them.
        take = min(sims.size, max(k * 4, k + 64))
        top_rows = np.argpartition(-sims, take - 1)[:take]
        top_rows = top_rows[np.argsort(-sims[top_rows])]

        hits: list[Hit] = []
        for row in top_rows:
            photo_id = row_to_photo.get(int(row))
            if photo_id is None:
                continue
            hits.append(Hit(photo_id=photo_id, score=float(sims[row])))
            if len(hits) >= k:
                break
        return hits
