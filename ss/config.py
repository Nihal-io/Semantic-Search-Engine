"""Index configuration and `.ss/` sidecar paths."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SIDECAR_NAME = ".ss"

# Bumped when a change makes an existing sidecar unreadable, forcing a rebuild.
SCHEMA_VERSION = 1

IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)

# Files smaller than this are icons/spacers, not photos.
MIN_FILE_BYTES = 4096


@dataclass(frozen=True)
class IndexConfig:
    """Model and threshold settings baked into a sidecar.

    Anything here that changes the meaning of a stored vector belongs in
    :meth:`fingerprint`, so a mismatch invalidates the index instead of silently
    comparing embeddings from two different models.
    """

    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    clip_dim: int = 512
    clip_batch: int = 32

    face_model: str = "Facenet512"
    face_detector: str = "yunet"
    face_dim: int = 512

    # Cosine similarity floor for calling a face the same person as a centroid.
    # Below this the face provider drops the photo entirely rather than ranking it low.
    face_sim_threshold: float = 0.55

    # DBSCAN over L2-normalised Facenet512 embeddings, in cosine distance.
    cluster_eps: float = 0.35
    cluster_min_samples: int = 3

    thumb_px: int = 320
    thumb_quality: int = 82

    # Reciprocal rank fusion constant. 60 is the value from the original RRF paper.
    rrf_k: int = 60
    rrf_weights: dict[str, float] = field(
        default_factory=lambda: {"scene": 1.0, "face": 1.0}
    )

    def fingerprint(self) -> dict[str, object]:
        """The subset of config that stored vectors depend on."""
        return {
            "schema": SCHEMA_VERSION,
            "clip_model": self.clip_model,
            "clip_pretrained": self.clip_pretrained,
            "clip_dim": self.clip_dim,
            "face_model": self.face_model,
            "face_detector": self.face_detector,
            "face_dim": self.face_dim,
        }


@dataclass(frozen=True)
class Paths:
    """Resolved locations inside a library's `.ss/` sidecar."""

    root: Path
    sidecar: Path

    @classmethod
    def for_root(cls, root: str | Path) -> "Paths":
        root = Path(root).expanduser().resolve()
        return cls(root=root, sidecar=root / SIDECAR_NAME)

    @property
    def meta(self) -> Path:
        return self.sidecar / "meta.json"

    @property
    def catalog(self) -> Path:
        return self.sidecar / "catalog.sqlite"

    @property
    def clip_vectors(self) -> Path:
        return self.sidecar / "clip.npy"

    @property
    def face_vectors(self) -> Path:
        return self.sidecar / "faces.npy"

    @property
    def thumbs(self) -> Path:
        return self.sidecar / "thumbs"

    def exists(self) -> bool:
        return self.sidecar.is_dir() and self.meta.is_file()

    def ensure(self) -> None:
        self.sidecar.mkdir(parents=True, exist_ok=True)
        self.thumbs.mkdir(parents=True, exist_ok=True)

    def thumb_for(self, photo_id: int) -> Path:
        # Fan out over 256 subdirectories; a flat folder with tens of thousands of
        # entries is slow to stat on NTFS.
        bucket = f"{photo_id % 256:02x}"
        return self.thumbs / bucket / f"{photo_id}.jpg"


def read_meta(paths: Paths) -> dict[str, object] | None:
    if not paths.meta.is_file():
        return None
    try:
        return json.loads(paths.meta.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_meta(paths: Paths, config: IndexConfig) -> None:
    payload = {"fingerprint": config.fingerprint(), "config": asdict(config)}
    paths.meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fingerprint_matches(paths: Paths, config: IndexConfig) -> bool:
    """True when an existing sidecar was built by a compatible configuration."""
    meta = read_meta(paths)
    if meta is None:
        return False
    return meta.get("fingerprint") == config.fingerprint()
