"""Group face embeddings into people, so a name only has to be typed once.

DBSCAN rather than k-means or agglomerative-with-fixed-k: the number of distinct
people in a photo library is unknown up front, and — more importantly — a real
library is full of strangers in the background. DBSCAN's noise label absorbs
one-off faces instead of forcing every stranger into somebody's cluster.
"""

from __future__ import annotations

import logging

import numpy as np

from .catalog import Catalog
from .config import IndexConfig
from .store import NumpyStore

log = logging.getLogger(__name__)

# cluster_id for faces DBSCAN considered noise: real detections, but not part of
# any recurring person. Distinct from NULL, which means "not yet clustered".
NOISE = -1


def centroid(vectors: np.ndarray) -> np.ndarray:
    """Mean of L2-normalised vectors, renormalised back onto the unit sphere."""
    mean = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def cluster_faces(
    catalog: Catalog, face_store: NumpyStore, config: IndexConfig
) -> dict[int, int]:
    """Cluster every unclustered face. Returns {cluster_id: face count}.

    Existing named clusters are left alone: re-running must not scramble labels
    the user has already applied.
    """
    from sklearn.cluster import DBSCAN

    faces = catalog.unclustered_faces()
    if not faces:
        return {}

    rows = [f.vec_row for f in faces]
    vectors = face_store.take(rows)

    # Try to attach to an already-named person before clustering, so newly added
    # photos of a known face inherit the name instead of forming a rival cluster.
    remaining_faces = []
    remaining_vectors = []
    matched = 0
    known = _named_centroids(catalog)

    for face, vector in zip(faces, vectors):
        person_id = _best_person(vector, known, config.face_sim_threshold)
        if person_id is not None:
            catalog.set_person_for_faces(person_id, [face.id])
            catalog.set_clusters([(_cluster_of_person(catalog, person_id), face.id)])
            matched += 1
        else:
            remaining_faces.append(face)
            remaining_vectors.append(vector)

    if matched:
        log.info("attached %d faces to already-named people", matched)

    if not remaining_faces:
        return {}

    matrix = np.stack(remaining_vectors)
    # Vectors are unit-norm, so cosine distance is the right metric and eps is
    # directly interpretable as 1 - cosine similarity.
    labels = DBSCAN(
        eps=config.cluster_eps,
        min_samples=config.cluster_min_samples,
        metric="cosine",
    ).fit_predict(matrix)

    offset = _next_cluster_id(catalog)
    assignments: list[tuple[int, int]] = []
    counts: dict[int, int] = {}

    for face, label in zip(remaining_faces, labels):
        cluster_id = NOISE if label == NOISE else int(label) + offset
        assignments.append((cluster_id, face.id))
        if cluster_id != NOISE:
            counts[cluster_id] = counts.get(cluster_id, 0) + 1

    catalog.set_clusters(assignments)
    log.info(
        "clustered %d faces into %d people (%d unmatched)",
        len(remaining_faces),
        len(counts),
        int((labels == NOISE).sum()),
    )
    return counts


def name_cluster(
    catalog: Catalog, face_store: NumpyStore, cluster_id: int, name: str
) -> int:
    """Attach ``name`` to every face in a cluster and refresh the centroid.

    Returns the person id. Naming an already-named cluster merges it into the
    existing person rather than creating a duplicate.
    """
    face_ids = catalog.faces_in_cluster(cluster_id)
    if not face_ids:
        raise ValueError(f"cluster {cluster_id} has no faces")

    person_id = catalog.upsert_person(name.strip())
    catalog.set_person_for_faces(person_id, face_ids)
    refresh_centroid(catalog, face_store, person_id)
    return person_id


def refresh_centroid(catalog: Catalog, face_store: NumpyStore, person_id: int) -> None:
    rows = catalog.face_rows_for_person(person_id)
    if not rows:
        return
    vectors = face_store.take(rows)
    catalog.set_centroid(person_id, centroid(vectors).astype(np.float32).tobytes())


def assign_new_faces(
    catalog: Catalog, face_store: NumpyStore, config: IndexConfig
) -> int:
    """Match freshly indexed faces against known people without re-clustering.

    Keeps incremental indexing cheap: adding one photo should not trigger a
    DBSCAN pass over the whole library.
    """
    known = _named_centroids(catalog)
    if not known:
        return 0

    faces = [f for f in catalog.unclustered_faces() if f.person_id is None]
    if not faces:
        return 0

    vectors = face_store.take([f.vec_row for f in faces])
    assigned = 0
    for face, vector in zip(faces, vectors):
        person_id = _best_person(vector, known, config.face_sim_threshold)
        if person_id is not None:
            catalog.set_person_for_faces(person_id, [face.id])
            assigned += 1
    return assigned


# --------------------------------------------------------------------- helpers


def _named_centroids(catalog: Catalog) -> dict[int, np.ndarray]:
    return {
        person_id: np.frombuffer(blob, dtype=np.float32)
        for person_id, blob in catalog.centroids().items()
    }


def _best_person(
    vector: np.ndarray, known: dict[int, np.ndarray], threshold: float
) -> int | None:
    best_id, best_score = None, threshold
    for person_id, center in known.items():
        if center.size != vector.size:
            continue
        score = float(np.dot(vector, center))
        if score >= best_score:
            best_id, best_score = person_id, score
    return best_id


def _cluster_of_person(catalog: Catalog, person_id: int) -> int | None:
    clusters = catalog.clusters_for_person(person_id)
    return clusters[0] if clusters else None


def _next_cluster_id(catalog: Catalog) -> int:
    return catalog.max_cluster_id() + 1
