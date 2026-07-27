"""A photo library and everything attached to it.

One object that owns the sidecar, the catalog, both vector stores, both encoders,
and the providers — so the server, the CLI, and tests all drive the same thing.
"""

from __future__ import annotations

import logging
import shutil
import threading

from .catalog import Catalog
from .cluster import assign_new_faces, cluster_faces, name_cluster
from .config import IndexConfig, Paths, fingerprint_matches, read_meta
from .encoders import ClipEncoder, FaceEncoder
from .fusion import reciprocal_rank_fusion
from .indexer import IndexStats, Indexer, Progress
from .providers import FaceProvider, SceneProvider
from .query import ParsedQuery, canonical_name, parse
from .store import NumpyStore

log = logging.getLogger(__name__)

# Providers are asked for more than the caller wants, because fusion reorders
# them and a photo ranked 40th by one signal can finish top-5 overall.
OVERFETCH = 5


class Library:
    """An indexed directory of photos."""

    def __init__(self, paths: Paths, config: IndexConfig):
        self.paths = paths
        self.config = config
        self.progress = Progress()

        self.paths.ensure()
        self.catalog = Catalog(paths.catalog)
        self.clip_store = NumpyStore(paths.clip_vectors, config.clip_dim)
        self.face_store = NumpyStore(paths.face_vectors, config.face_dim)

        self.clip_encoder = ClipEncoder(config)
        self.face_encoder = FaceEncoder(config)

        self.scene = SceneProvider(self.clip_store, self.catalog, self.clip_encoder)
        self.faces = FaceProvider(self.face_store, self.catalog, config)
        self.providers = [self.scene, self.faces]

        self._index_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # -------------------------------------------------------------- lifecycle

    @classmethod
    def open(cls, root, config: IndexConfig | None = None) -> "Library":
        """Open a library, creating and/or invalidating its sidecar as needed."""
        config = config or IndexConfig()
        paths = Paths.for_root(root)

        if not paths.root.is_dir():
            raise NotADirectoryError(f"{paths.root} is not a directory")

        if paths.exists() and not fingerprint_matches(paths, config):
            # The vectors on disk came from different models and cannot be
            # compared against new ones. Rebuilding beats silently mixing
            # embedding spaces and returning nonsense.
            old = (read_meta(paths) or {}).get("fingerprint", {})
            log.warning("sidecar built with different models (%s); rebuilding", old)
            cls._reset_sidecar(paths)

        return cls(paths, config)

    @staticmethod
    def _reset_sidecar(paths: Paths) -> None:
        for path in (paths.catalog, paths.clip_vectors, paths.face_vectors):
            path.unlink(missing_ok=True)
        # WAL companions would otherwise resurrect the old catalog.
        for suffix in ("-wal", "-shm"):
            paths.catalog.with_name(paths.catalog.name + suffix).unlink(missing_ok=True)
        shutil.rmtree(paths.thumbs, ignore_errors=True)

    @property
    def is_indexed(self) -> bool:
        return self.catalog.live_photo_count() > 0

    def close(self) -> None:
        self.catalog.close()

    # ---------------------------------------------------------------- indexing

    def start_indexing(self) -> None:
        """Kick off indexing on a background thread if one is not already running."""
        with self._lock:
            if self._index_thread and self._index_thread.is_alive():
                return
            self._index_thread = threading.Thread(
                target=self._index_and_cluster, name="ss-indexer", daemon=True
            )
            self._index_thread.start()

    def index_now(self) -> IndexStats:
        """Synchronous index — used by the CLI and by tests."""
        return self._index_and_cluster()

    def _index_and_cluster(self) -> IndexStats:
        indexer = Indexer(
            self.paths,
            self.catalog,
            self.config,
            self.clip_store,
            self.face_store,
            self.clip_encoder,
            self.face_encoder,
            self.progress,
        )
        stats = indexer.run()

        if self.progress.state == "error":
            return stats

        try:
            self.progress.state = "clustering"
            self.progress.message = "Grouping faces"
            assign_new_faces(self.catalog, self.face_store, self.config)
            cluster_faces(self.catalog, self.face_store, self.config)
        except Exception as exc:  # noqa: BLE001 - search still works without clusters
            log.exception("clustering failed")
            self.progress.message = f"Indexed, but grouping faces failed: {exc}"
        else:
            self.progress.message = Indexer._summary(stats)

        self.progress.state = "ready"
        return stats

    def name_face_cluster(self, cluster_id: int, name: str) -> int:
        return name_cluster(self.catalog, self.face_store, cluster_id, name)

    def status(self) -> dict:
        snapshot = self.progress.snapshot()
        snapshot["photo_count"] = self.catalog.live_photo_count()
        snapshot["root"] = str(self.paths.root)
        return snapshot

    # ------------------------------------------------------------------ search

    def parse_query(self, text: str, dismissed: list[str] | None = None) -> ParsedQuery:
        names = [p.name for p in self.catalog.people()]
        # Dismissals arrive from a URL parameter, so normalise them back to the
        # catalog's spelling before they are echoed into the UI.
        tidy = [canonical_name(d, names) for d in (dismissed or [])]
        return parse(text, names, tidy)

    def search(
        self, text: str, limit: int = 60, dismissed: list[str] | None = None
    ) -> dict:
        """Run the query through every provider it engages and fuse the results."""
        parsed = self.parse_query(text, dismissed)

        if parsed.is_empty:
            return {
                "query": text,
                "parsed": _describe(parsed),
                "engaged": [],
                "results": [],
                "note": None,
            }

        per_provider = {}
        for provider in self.providers:
            if provider.handles(parsed):
                per_provider[provider.name] = provider.search(
                    parsed, limit * OVERFETCH
                )

        fused = reciprocal_rank_fusion(
            per_provider,
            k=self.config.rrf_k,
            weights=self.config.rrf_weights,
            limit=limit,
        )

        photos = self.catalog.photos_by_ids([hit.photo_id for hit in fused])
        results = []
        for hit in fused:
            meta = photos.get(hit.photo_id)
            if meta is None:
                continue
            results.append(
                {
                    "id": hit.photo_id,
                    "relpath": meta["relpath"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "score": round(hit.score, 6),
                    "matched": sorted(hit.ranks),
                }
            )

        return {
            "query": text,
            "parsed": _describe(parsed),
            "engaged": sorted(per_provider),
            "results": results,
            "note": self._note(parsed, per_provider),
        }

    def _note(self, parsed: ParsedQuery, per_provider: dict) -> str | None:
        """Explain a result set that will not match what the user expected.

        Only names already in the catalog are ever parsed as people, so an
        unrecognised name simply falls through to CLIP as scene text. That is a
        reasonable default — it still finds photos captioned like the query —
        but it means a typo'd or unlabelled name looks like a working search.
        The People panel is where that gets fixed.
        """
        if parsed.has_face and not per_provider.get("face"):
            return (
                f"No photos found containing {', '.join(parsed.people)}"
                + (" — showing scene matches instead." if parsed.has_scene else ".")
            )
        return None


def _describe(parsed: ParsedQuery) -> dict:
    return {
        "people": list(parsed.people),
        "scene": parsed.scene,
        "dismissed": list(parsed.dismissed),
    }
