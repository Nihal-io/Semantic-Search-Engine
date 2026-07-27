"""Face detection and identity embedding via DeepFace / Facenet512.

Detection with YuNet rather than RetinaFace: on a CPU-only machine RetinaFace
costs roughly a second per photo, which turns indexing a real library into an
overnight job. YuNet gives up some recall on small background faces and hard
profiles, and buys back an order of magnitude of throughput.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

from ..config import IndexConfig

log = logging.getLogger(__name__)

# Detections below this confidence are usually texture, not people.
MIN_DETECTION_CONFIDENCE = 0.55

# A face smaller than this on the long edge carries too little signal to identify
# reliably, and would only pollute clustering.
MIN_FACE_PX = 40

# Guard against pathological group shots dominating an index.
MAX_FACES_PER_PHOTO = 20


@dataclass(frozen=True)
class DetectedFace:
    """One face found in one photo."""

    box: tuple[int, int, int, int]  # x, y, w, h in original-image pixels
    confidence: float
    embedding: np.ndarray  # (512,) L2-normalised


class FaceEncoder:
    """Detect faces and embed each one as a 512-dim identity vector."""

    def __init__(self, config: IndexConfig | None = None):
        self.config = config or IndexConfig()
        self._loaded = False
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self.config.face_dim

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            # Importing ss first guarantees TF_USE_LEGACY_KERAS is already set;
            # DeepFace targets the tf.keras 2.x API that Keras 3 removed.
            import ss  # noqa: F401
            from deepface import DeepFace

            log.info("warming up %s / %s", self.config.face_model,
                     self.config.face_detector)
            # Build both models now rather than paying for it inside the first
            # photo's timing.
            DeepFace.build_model(self.config.face_model)
            self._loaded = True

    def detect_and_embed(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Find every usable face in a BGR image and embed it.

        Returns an empty list for photos with no faces, which is the common case
        in a real library (screenshots, landscapes, food) and must stay cheap.
        """
        self._ensure_loaded()
        from deepface import DeepFace

        try:
            results = DeepFace.represent(
                img_path=image_bgr,
                model_name=self.config.face_model,
                detector_backend=self.config.face_detector,
                # Photos without faces are normal here, not an error condition.
                enforce_detection=False,
                align=True,
                max_faces=MAX_FACES_PER_PHOTO,
            )
        except Exception as exc:  # noqa: BLE001 - one bad photo must not stop an index
            log.debug("face embedding failed: %s", exc)
            return []

        height, width = image_bgr.shape[:2]
        faces: list[DetectedFace] = []

        for item in results or []:
            confidence = float(item.get("face_confidence") or 0.0)
            area = item.get("facial_area") or {}
            x = int(area.get("x", 0))
            y = int(area.get("y", 0))
            w = int(area.get("w", 0))
            h = int(area.get("h", 0))

            # With enforce_detection=False, DeepFace reports the whole frame as a
            # single zero-confidence "face" when it finds nothing. That sentinel
            # would otherwise become a bogus identity vector for every landscape
            # photo in the library.
            if confidence < MIN_DETECTION_CONFIDENCE:
                continue
            if w >= width and h >= height:
                continue
            if w < MIN_FACE_PX or h < MIN_FACE_PX:
                continue

            embedding = np.asarray(item.get("embedding"), dtype=np.float32)
            if embedding.size != self.dim:
                continue
            norm = np.linalg.norm(embedding)
            if norm <= 0:
                continue

            faces.append(
                DetectedFace(
                    box=(x, y, w, h),
                    confidence=confidence,
                    embedding=embedding / norm,
                )
            )

        return faces
