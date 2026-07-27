"""SQLite catalog: what is in the library, and where its vectors live.

The relational side of the index. Embeddings themselves live in `.npy` memmaps
(see :mod:`ss.store`); a row here points at a row there via ``vec_row``.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

# vec_row for a record that has been catalogued but not yet encoded.
UNENCODED = -1

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id         INTEGER PRIMARY KEY,
    relpath    TEXT    NOT NULL UNIQUE,
    mtime      REAL    NOT NULL,
    size       INTEGER NOT NULL,
    width      INTEGER,
    height     INTEGER,
    vec_row    INTEGER NOT NULL DEFAULT -1,
    indexed_at REAL,
    deleted    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS photos_pending  ON photos(vec_row) WHERE vec_row < 0;
CREATE INDEX IF NOT EXISTS photos_live     ON photos(deleted, id);

CREATE TABLE IF NOT EXISTS faces (
    id         INTEGER PRIMARY KEY,
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x          INTEGER NOT NULL,
    y          INTEGER NOT NULL,
    w          INTEGER NOT NULL,
    h          INTEGER NOT NULL,
    det_score  REAL    NOT NULL DEFAULT 0,
    vec_row    INTEGER NOT NULL DEFAULT -1,
    cluster_id INTEGER,
    person_id  INTEGER REFERENCES people(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS faces_photo   ON faces(photo_id);
CREATE INDEX IF NOT EXISTS faces_cluster ON faces(cluster_id);
CREATE INDEX IF NOT EXISTS faces_person  ON faces(person_id);

CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    centroid   BLOB,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS counters (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class PhotoRow:
    id: int
    relpath: str
    mtime: float
    size: int
    vec_row: int


@dataclass(frozen=True)
class FaceRow:
    id: int
    photo_id: int
    box: tuple[int, int, int, int]
    det_score: float
    vec_row: int
    cluster_id: int | None
    person_id: int | None


@dataclass(frozen=True)
class Person:
    id: int
    name: str


class Catalog:
    """Thread-local SQLite handles over one library's catalog.

    The indexer writes from a background thread while request handlers read from
    the server's threadpool, so each thread gets its own connection rather than
    sharing one behind a lock.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self._init_schema()

    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        with self.conn as conn:
            conn.executescript(SCHEMA)

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ---------------------------------------------------------------- counters

    def _next_rows(self, key: str, count: int) -> int:
        """Reserve ``count`` consecutive vector rows and return the first index."""
        with self._write_lock, self.conn as conn:
            cur = conn.execute("SELECT value FROM counters WHERE key = ?", (key,))
            row = cur.fetchone()
            start = row["value"] if row else 0
            conn.execute(
                "INSERT INTO counters(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, start + count),
            )
        return start

    def reserve_photo_rows(self, count: int) -> int:
        return self._next_rows("clip_rows", count)

    def reserve_face_rows(self, count: int) -> int:
        return self._next_rows("face_rows", count)

    def row_counts(self) -> tuple[int, int]:
        """(allocated clip rows, allocated face rows) — the height of each memmap."""
        cur = self.conn.execute(
            "SELECT key, value FROM counters WHERE key IN ('clip_rows','face_rows')"
        )
        values = {r["key"]: r["value"] for r in cur}
        return values.get("clip_rows", 0), values.get("face_rows", 0)

    # ------------------------------------------------------------------ photos

    def signatures(self) -> dict[str, tuple[int, float, int, int, int]]:
        """relpath -> (id, mtime, size, vec_row, deleted) for every known photo.

        Soft-deleted rows are included so that a file which comes back is revived
        rather than duplicated -- and so the scan can tell the difference between
        "unchanged and live" and "unchanged but flagged deleted".
        """
        cur = self.conn.execute(
            "SELECT id, relpath, mtime, size, vec_row, deleted FROM photos"
        )
        return {
            r["relpath"]: (
                r["id"],
                r["mtime"],
                r["size"],
                r["vec_row"],
                r["deleted"],
            )
            for r in cur
        }

    def add_photos(self, records: Sequence[tuple[str, float, int]]) -> None:
        """Insert or refresh catalogued photos, marking them for (re)encoding."""
        if not records:
            return
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "INSERT INTO photos(relpath, mtime, size, vec_row, deleted) "
                "VALUES(?, ?, ?, -1, 0) "
                "ON CONFLICT(relpath) DO UPDATE SET "
                "  mtime = excluded.mtime, size = excluded.size, "
                "  vec_row = -1, deleted = 0",
                records,
            )

    def mark_deleted(self, relpaths: Iterable[str]) -> int:
        relpaths = list(relpaths)
        if not relpaths:
            return 0
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "UPDATE photos SET deleted = 1 WHERE relpath = ?",
                [(p,) for p in relpaths],
            )
        return len(relpaths)

    def revive(self, relpaths: Iterable[str]) -> int:
        """Clear the deleted flag on photos that are back on disk unchanged.

        Deliberately leaves ``vec_row`` alone: the embeddings are still valid, so
        a file that was moved away and back costs nothing to restore.
        """
        relpaths = list(relpaths)
        if not relpaths:
            return 0
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "UPDATE photos SET deleted = 0 WHERE relpath = ?",
                [(p,) for p in relpaths],
            )
        return len(relpaths)

    def pending_photos(self) -> list[PhotoRow]:
        """Live photos that still need encoding, oldest catalogued first."""
        cur = self.conn.execute(
            "SELECT id, relpath, mtime, size, vec_row FROM photos "
            "WHERE vec_row < 0 AND deleted = 0 ORDER BY id"
        )
        return [
            PhotoRow(r["id"], r["relpath"], r["mtime"], r["size"], r["vec_row"])
            for r in cur
        ]

    def finish_photo(
        self,
        photo_id: int,
        vec_row: int,
        width: int,
        height: int,
    ) -> None:
        with self._write_lock, self.conn as conn:
            conn.execute(
                "UPDATE photos SET vec_row = ?, width = ?, height = ?, indexed_at = ? "
                "WHERE id = ?",
                (vec_row, width, height, time.time(), photo_id),
            )

    def live_photo_count(self) -> int:
        cur = self.conn.execute(
            "SELECT COUNT(*) AS n FROM photos WHERE deleted = 0 AND vec_row >= 0"
        )
        return cur.fetchone()["n"]

    def list_photos(self, offset: int = 0, limit: int = 200) -> list[dict]:
        cur = self.conn.execute(
            "SELECT id, relpath, width, height FROM photos "
            "WHERE deleted = 0 AND vec_row >= 0 ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return [dict(r) for r in cur]

    def photo_path(self, photo_id: int) -> str | None:
        cur = self.conn.execute(
            "SELECT relpath FROM photos WHERE id = ?", (photo_id,)
        )
        row = cur.fetchone()
        return row["relpath"] if row else None

    def photos_by_ids(self, ids: Sequence[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        cur = self.conn.execute(
            f"SELECT id, relpath, width, height FROM photos "
            f"WHERE id IN ({marks}) AND deleted = 0",
            tuple(ids),
        )
        return {r["id"]: dict(r) for r in cur}

    def rows_to_photo_ids(self) -> dict[int, int]:
        """vec_row -> photo id, for live photos only."""
        cur = self.conn.execute(
            "SELECT id, vec_row FROM photos WHERE deleted = 0 AND vec_row >= 0"
        )
        return {r["vec_row"]: r["id"] for r in cur}

    # ------------------------------------------------------------------- faces

    def clear_faces_for(self, photo_id: int) -> None:
        """Drop stale detections before re-encoding a changed photo."""
        with self._write_lock, self.conn as conn:
            conn.execute("DELETE FROM faces WHERE photo_id = ?", (photo_id,))

    def add_faces(self, records: Sequence[tuple]) -> None:
        """records: (photo_id, x, y, w, h, det_score, vec_row)"""
        if not records:
            return
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "INSERT INTO faces(photo_id, x, y, w, h, det_score, vec_row) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                records,
            )

    def all_faces(self) -> list[FaceRow]:
        cur = self.conn.execute(
            "SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, f.det_score, f.vec_row, "
            "       f.cluster_id, f.person_id "
            "FROM faces f JOIN photos p ON p.id = f.photo_id "
            "WHERE f.vec_row >= 0 AND p.deleted = 0 ORDER BY f.id"
        )
        return [
            FaceRow(
                r["id"],
                r["photo_id"],
                (r["x"], r["y"], r["w"], r["h"]),
                r["det_score"],
                r["vec_row"],
                r["cluster_id"],
                r["person_id"],
            )
            for r in cur
        ]

    def unclustered_faces(self) -> list[FaceRow]:
        cur = self.conn.execute(
            "SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, f.det_score, f.vec_row, "
            "       f.cluster_id, f.person_id "
            "FROM faces f JOIN photos p ON p.id = f.photo_id "
            "WHERE f.vec_row >= 0 AND p.deleted = 0 AND f.cluster_id IS NULL "
            "ORDER BY f.id"
        )
        return [
            FaceRow(
                r["id"],
                r["photo_id"],
                (r["x"], r["y"], r["w"], r["h"]),
                r["det_score"],
                r["vec_row"],
                r["cluster_id"],
                r["person_id"],
            )
            for r in cur
        ]

    def set_clusters(self, assignments: Sequence[tuple[int | None, int]]) -> None:
        """assignments: (cluster_id, face_id)"""
        if not assignments:
            return
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "UPDATE faces SET cluster_id = ? WHERE id = ?", assignments
            )

    def set_person_for_faces(
        self, person_id: int | None, face_ids: Sequence[int]
    ) -> None:
        if not face_ids:
            return
        with self._write_lock, self.conn as conn:
            conn.executemany(
                "UPDATE faces SET person_id = ? WHERE id = ?",
                [(person_id, fid) for fid in face_ids],
            )

    def faces_in_cluster(self, cluster_id: int) -> list[int]:
        cur = self.conn.execute(
            "SELECT f.id FROM faces f JOIN photos p ON p.id = f.photo_id "
            "WHERE f.cluster_id = ? AND p.deleted = 0",
            (cluster_id,),
        )
        return [r["id"] for r in cur]

    def clusters_for_person(self, person_id: int) -> list[int]:
        cur = self.conn.execute(
            "SELECT DISTINCT cluster_id FROM faces "
            "WHERE person_id = ? AND cluster_id IS NOT NULL AND cluster_id >= 0",
            (person_id,),
        )
        return [r["cluster_id"] for r in cur]

    def max_cluster_id(self) -> int:
        cur = self.conn.execute("SELECT MAX(cluster_id) AS m FROM faces")
        row = cur.fetchone()
        return row["m"] if row and row["m"] is not None else -1

    def unnamed_clusters(self, limit: int = 100) -> list[dict]:
        """Clusters with no name yet, biggest first — the labelling queue.

        Returns a representative face per cluster: the highest-confidence
        detection, which is the one most likely to be recognisable to a human.
        """
        cur = self.conn.execute(
            "SELECT f.cluster_id AS cluster_id, "
            "       COUNT(*) AS face_count, "
            "       COUNT(DISTINCT f.photo_id) AS photo_count "
            "FROM faces f JOIN photos p ON p.id = f.photo_id "
            "WHERE f.cluster_id IS NOT NULL AND f.cluster_id >= 0 "
            "  AND f.person_id IS NULL AND p.deleted = 0 "
            "GROUP BY f.cluster_id ORDER BY face_count DESC LIMIT ?",
            (limit,),
        )
        clusters = [dict(r) for r in cur]
        for entry in clusters:
            entry["faces"] = self.sample_faces(entry["cluster_id"], limit=6)
        return clusters

    def sample_faces(self, cluster_id: int, limit: int = 6) -> list[dict]:
        cur = self.conn.execute(
            "SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, f.det_score "
            "FROM faces f JOIN photos p ON p.id = f.photo_id "
            "WHERE f.cluster_id = ? AND p.deleted = 0 "
            "ORDER BY f.det_score DESC LIMIT ?",
            (cluster_id, limit),
        )
        return [dict(r) for r in cur]

    def face_by_id(self, face_id: int) -> dict | None:
        cur = self.conn.execute(
            "SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, p.relpath "
            "FROM faces f JOIN photos p ON p.id = f.photo_id WHERE f.id = ?",
            (face_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def face_rows_for_person(self, person_id: int) -> list[int]:
        cur = self.conn.execute(
            "SELECT vec_row FROM faces WHERE person_id = ? AND vec_row >= 0",
            (person_id,),
        )
        return [r["vec_row"] for r in cur]

    def face_row_to_photo(self) -> dict[int, int]:
        """face vec_row -> photo id, live photos only."""
        cur = self.conn.execute(
            "SELECT f.vec_row, f.photo_id FROM faces f "
            "JOIN photos p ON p.id = f.photo_id "
            "WHERE f.vec_row >= 0 AND p.deleted = 0"
        )
        return {r["vec_row"]: r["photo_id"] for r in cur}

    # ------------------------------------------------------------------ people

    def people(self) -> list[Person]:
        cur = self.conn.execute("SELECT id, name FROM people ORDER BY name")
        return [Person(r["id"], r["name"]) for r in cur]

    def person_by_name(self, name: str) -> Person | None:
        cur = self.conn.execute(
            "SELECT id, name FROM people WHERE name = ? COLLATE NOCASE", (name,)
        )
        row = cur.fetchone()
        return Person(row["id"], row["name"]) if row else None

    def upsert_person(self, name: str) -> int:
        with self._write_lock, self.conn as conn:
            conn.execute(
                "INSERT INTO people(name, created_at) VALUES(?, ?) "
                "ON CONFLICT(name) DO NOTHING",
                (name, time.time()),
            )
            cur = conn.execute(
                "SELECT id FROM people WHERE name = ? COLLATE NOCASE", (name,)
            )
            return cur.fetchone()["id"]

    def set_centroid(self, person_id: int, blob: bytes) -> None:
        with self._write_lock, self.conn as conn:
            conn.execute(
                "UPDATE people SET centroid = ? WHERE id = ?", (blob, person_id)
            )

    def centroids(self) -> dict[int, bytes]:
        cur = self.conn.execute(
            "SELECT id, centroid FROM people WHERE centroid IS NOT NULL"
        )
        return {r["id"]: r["centroid"] for r in cur}

    def person_photo_counts(self) -> dict[int, int]:
        cur = self.conn.execute(
            "SELECT person_id, COUNT(DISTINCT photo_id) AS n FROM faces "
            "WHERE person_id IS NOT NULL GROUP BY person_id"
        )
        return {r["person_id"]: r["n"] for r in cur}
