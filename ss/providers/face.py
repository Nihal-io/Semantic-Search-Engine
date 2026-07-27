"""Face retrieval: named person -> matching faces -> the photos containing them."""

from __future__ import annotations

import numpy as np

from ..catalog import Catalog
from ..config import IndexConfig
from ..query import ParsedQuery
from ..store import NumpyStore
from .base import Hit

# Cap on how many labelled faces of a person are used as exemplars. Beyond this
# the extra comparisons buy nothing but cost time on every query.
MAX_EXEMPLARS = 64


class FaceProvider:
    """Ranks photos by how confidently they contain the named person.

    Scoring is max-over-exemplars rather than distance to a single centroid. A
    centroid averages away real within-person variation -- glasses on and off,
    a decade apart, harsh side lighting -- and the average can end up closer to
    nobody in particular. Matching against the nearest labelled example of that
    person handles those cases directly.

    Photos below ``face_sim_threshold`` are dropped rather than ranked low. This
    is what stops fusion from surfacing a beach photo that does not contain the
    person at all: for "Nihal at a beach" the face provider must contribute a
    list of photos that genuinely have Nihal in them, otherwise a strong CLIP
    score alone could carry a stranger's beach photo to the top.
    """

    name = "face"

    def __init__(self, store: NumpyStore, catalog: Catalog, config: IndexConfig):
        self.store = store
        self.catalog = catalog
        self.config = config

    def handles(self, query: ParsedQuery) -> bool:
        if not query.has_face:
            return False
        return any(self.catalog.person_by_name(n) for n in query.people)

    def _exemplars(self, person_id: int) -> np.ndarray | None:
        rows = self.catalog.face_rows_for_person(person_id)
        if not rows:
            return None
        if len(rows) > MAX_EXEMPLARS:
            # Even stride keeps coverage across the whole labelled set rather
            # than clustering on whichever faces happened to be indexed first.
            step = len(rows) / MAX_EXEMPLARS
            rows = [rows[int(i * step)] for i in range(MAX_EXEMPLARS)]
        return self.store.take(rows)

    def search(self, query: ParsedQuery, k: int) -> list[Hit]:
        if not query.has_face or self.store.rows == 0:
            return []

        face_row_to_photo = self.catalog.face_row_to_photo()
        if not face_row_to_photo:
            return []

        # A photo satisfies a multi-name query only if every named person is in
        # it, so scores are intersected across people, not unioned.
        per_person: list[dict[int, float]] = []

        for name in query.people:
            person = self.catalog.person_by_name(name)
            if person is None:
                continue
            exemplars = self._exemplars(person.id)
            if exemplars is None:
                continue

            sims = self.store.max_similarities(exemplars)
            keep = np.flatnonzero(sims >= self.config.face_sim_threshold)
            if keep.size == 0:
                per_person.append({})
                continue

            # Roll faces up to photos: a photo is as good as its best matching face.
            best: dict[int, float] = {}
            for row in keep:
                photo_id = face_row_to_photo.get(int(row))
                if photo_id is None:
                    continue
                score = float(sims[row])
                if score > best.get(photo_id, -1.0):
                    best[photo_id] = score
            per_person.append(best)

        if not per_person:
            return []

        combined = per_person[0]
        for other in per_person[1:]:
            combined = {
                pid: min(score, other[pid])
                for pid, score in combined.items()
                if pid in other
            }

        hits = [Hit(photo_id=pid, score=score) for pid, score in combined.items()]
        hits.sort(key=lambda h: (-h.score, h.photo_id))
        return hits[:k]
