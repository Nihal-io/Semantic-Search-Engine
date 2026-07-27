"""Turn a directory of photos into a searchable index.

Runs on a background thread so the UI is usable from the first moment, and
commits incrementally so an interrupted run resumes where it stopped rather than
starting over. On a CPU-only machine that resumability is not a nicety: a large
library is a long job, and losing it to a closed laptop lid would be brutal.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .catalog import Catalog
from .config import IndexConfig, Paths, write_meta
from .encoders import ClipEncoder, FaceEncoder
from .imageio import FACE_MAX_PX, prepare, scaled_box
from .scan import scan
from .store import NumpyStore

log = logging.getLogger(__name__)

# Flush vectors and thumbnails to disk this often. Small enough that a crash
# costs little work, large enough that saving is not the bottleneck.
CHECKPOINT_EVERY = 64

# Decode threads. Pillow/OpenCV release the GIL during decode, so this genuinely
# overlaps with model inference on the main thread.
DECODE_THREADS = 6


@dataclass
class Progress:
    """Live indexing state, polled by the UI."""

    state: str = "idle"  # idle | scanning | indexing | clustering | ready | error
    done: int = 0
    total: int = 0
    message: str = ""
    faces_found: int = 0
    started_at: float = 0.0
    error: str | None = None

    def snapshot(self) -> dict:
        elapsed = time.time() - self.started_at if self.started_at else 0.0
        rate = self.done / elapsed if elapsed > 0 and self.done else 0.0
        remaining = (self.total - self.done) / rate if rate > 0 else None
        return {
            "state": self.state,
            "done": self.done,
            "total": self.total,
            "message": self.message,
            "faces_found": self.faces_found,
            "elapsed": round(elapsed, 1),
            "rate": round(rate, 2),
            "eta": round(remaining) if remaining is not None else None,
            "error": self.error,
        }


@dataclass
class IndexStats:
    added: int = 0
    removed: int = 0
    revived: int = 0
    unchanged: int = 0
    faces: int = 0
    failed: list[str] = field(default_factory=list)
    seconds: float = 0.0


class Indexer:
    """Owns the encode-and-persist pipeline for one library."""

    def __init__(
        self,
        paths: Paths,
        catalog: Catalog,
        config: IndexConfig,
        clip_store: NumpyStore,
        face_store: NumpyStore,
        clip_encoder: ClipEncoder,
        face_encoder: FaceEncoder,
        progress: Progress | None = None,
    ):
        self.paths = paths
        self.catalog = catalog
        self.config = config
        self.clip_store = clip_store
        self.face_store = face_store
        self.clip = clip_encoder
        self.faces = face_encoder
        self.progress = progress or Progress()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    # ------------------------------------------------------------------ public

    def run(self, on_complete: Callable[[IndexStats], None] | None = None) -> IndexStats:
        started = time.time()
        stats = IndexStats()
        try:
            self.progress.started_at = started
            self.progress.state = "scanning"
            self.progress.message = "Looking for photos"

            diff = scan(self.paths.root, self.catalog.signatures())
            self.catalog.add_photos(diff.changed)
            self.catalog.mark_deleted(diff.missing)
            self.catalog.revive(diff.revived)

            stats.removed = len(diff.missing)
            stats.revived = len(diff.revived)
            stats.unchanged = diff.unchanged

            pending = self.catalog.pending_photos()
            self.progress.total = len(pending)
            self.progress.done = 0

            if pending:
                self.progress.state = "indexing"
                self.progress.message = f"Encoding {len(pending)} photos"
                self._encode_all(pending, stats)
            else:
                self.progress.message = "Index up to date"

            self._persist()
            write_meta(self.paths, self.config)

            self.progress.state = "ready"
            stats.seconds = time.time() - started
            stats.added = self.progress.done
            self.progress.message = self._summary(stats)
            log.info("index complete: %s", self.progress.message)
        except Exception as exc:  # noqa: BLE001 - surface failures to the UI
            log.exception("indexing failed")
            self.progress.state = "error"
            self.progress.error = str(exc)
            self.progress.message = f"Indexing failed: {exc}"
        finally:
            if on_complete:
                on_complete(stats)
        return stats

    @staticmethod
    def _summary(stats: IndexStats) -> str:
        bits = []
        if stats.added:
            bits.append(f"{stats.added} photos encoded")
        if stats.faces:
            bits.append(f"{stats.faces} faces found")
        if stats.unchanged:
            bits.append(f"{stats.unchanged} unchanged")
        if stats.removed:
            bits.append(f"{stats.removed} removed")
        if stats.failed:
            bits.append(f"{len(stats.failed)} unreadable")
        return ", ".join(bits) or "Nothing to do"

    # ----------------------------------------------------------------- private

    def _encode_all(self, pending, stats: IndexStats) -> None:
        """Decode on worker threads, run both models on this thread."""
        batch_size = self.config.clip_batch
        buffer: list = []
        since_checkpoint = 0

        with ThreadPoolExecutor(max_workers=DECODE_THREADS) as pool:
            # imap-style laziness matters: submitting all 50k at once would hold
            # every decoded photo in memory at the same time.
            for item in _lazy_map(pool, pending, self._prepare_one, DECODE_THREADS * 2):
                if self._cancel.is_set():
                    self.progress.message = "Cancelled"
                    break
                if item is None:
                    stats.failed.append("unreadable")
                    self.progress.done += 1
                    continue

                buffer.append(item)
                if len(buffer) >= batch_size:
                    since_checkpoint += self._flush_batch(buffer, stats)
                    buffer = []
                    if since_checkpoint >= CHECKPOINT_EVERY:
                        self._persist()
                        since_checkpoint = 0

            if buffer and not self._cancel.is_set():
                self._flush_batch(buffer, stats)

    def _prepare_one(self, photo):
        full = self.paths.root / photo.relpath
        return prepare(
            Path(full),
            photo.id,
            photo.relpath,
            thumb_px=self.config.thumb_px,
            thumb_quality=self.config.thumb_quality,
        )

    def _flush_batch(self, batch: list, stats: IndexStats) -> int:
        """Embed one batch of photos and write everything it produced."""
        # CLIP is genuinely batched; this is where the throughput comes from.
        clip_vectors = self.clip.encode_prepared([item.clip_rgb for item in batch])

        start_row = self.catalog.reserve_photo_rows(len(batch))
        rows = list(range(start_row, start_row + len(batch)))
        self.clip_store.put_many(rows, clip_vectors)

        for offset, item in enumerate(batch):
            row = rows[offset]

            # Faces run one photo at a time -- DeepFace does not batch cleanly,
            # and detection dominates the cost regardless.
            detected = self.faces.detect_and_embed(item.face_bgr)
            if detected:
                self._store_faces(item, detected)
                stats.faces += len(detected)
                self.progress.faces_found += len(detected)

            if item.thumb_bytes:
                thumb_path = self.paths.thumb_for(item.photo_id)
                thumb_path.parent.mkdir(parents=True, exist_ok=True)
                thumb_path.write_bytes(item.thumb_bytes)

            self.catalog.finish_photo(item.photo_id, row, item.width, item.height)
            self.progress.done += 1
            self.progress.message = f"Encoded {self.progress.done}/{self.progress.total}"

        return len(batch)

    def _store_faces(self, item, detected) -> None:
        # Detection ran on a downscaled copy, so boxes need mapping back to the
        # original resolution before they are stored or drawn.
        face_h, face_w = item.face_bgr.shape[:2]
        rows_start = self.catalog.reserve_face_rows(len(detected))

        self.catalog.clear_faces_for(item.photo_id)

        records = []
        vectors = []
        vec_rows = []
        for i, face in enumerate(detected):
            box = scaled_box(
                face.box, (face_w, face_h), (item.width, item.height)
            )
            row = rows_start + i
            records.append(
                (item.photo_id, box[0], box[1], box[2], box[3], face.confidence, row)
            )
            vectors.append(face.embedding)
            vec_rows.append(row)

        self.face_store.put_many(vec_rows, np.stack(vectors))
        self.catalog.add_faces(records)

    def _persist(self) -> None:
        self.clip_store.flush()
        self.face_store.flush()


def _lazy_map(pool: ThreadPoolExecutor, items, fn, lookahead: int):
    """Map ``fn`` over ``items`` keeping at most ``lookahead`` futures in flight.

    ``Executor.map`` submits everything immediately, which for a large library
    would decode far ahead of the models and hold every result in memory.
    """
    from collections import deque

    iterator = iter(items)
    futures: deque = deque()

    for item in iterator:
        futures.append(pool.submit(fn, item))
        if len(futures) >= lookahead:
            break

    while futures:
        yield futures.popleft().result()
        nxt = next(iterator, None)
        if nxt is not None:
            futures.append(pool.submit(fn, nxt))
