"""Decode, orient, and resize photos for the two encoders.

Kept free of torch/tensorflow imports so it can run on a worker thread while the
main thread holds the models.

Decoding is the parallelisable half of indexing, and it happens on threads rather
than processes: Pillow and OpenCV both release the GIL during decode, so threads
already scale across cores, while a process pool would mean pickling several MB of
pixel data per photo and paying for it again on the receiving end.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

# CLIP ViT-B-32 input resolution.
CLIP_PX = 224

# Face detection runs on a downscaled copy; YuNet gains nothing from full
# resolution and costs linearly more time.
FACE_MAX_PX = 1024

Image.MAX_IMAGE_PIXELS = 200_000_000  # tolerate panoramas, still refuse decompression bombs


@dataclass
class Prepared:
    """Everything the encoders need from one photo, decoded exactly once."""

    photo_id: int
    relpath: str
    width: int
    height: int
    clip_rgb: np.ndarray  # (224, 224, 3) uint8, resized + centre-cropped
    face_bgr: np.ndarray  # (h, w, 3) uint8 BGR, long edge <= FACE_MAX_PX
    thumb_bytes: bytes | None


def _resize_crop(image: Image.Image, size: int) -> Image.Image:
    """Shortest side to ``size``, then centre crop — matching CLIP's transform."""
    w, h = image.size
    scale = size / min(w, h)
    new = (max(size, round(w * scale)), max(size, round(h * scale)))
    image = image.resize(new, Image.BICUBIC)
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


def _downscale(image: Image.Image, max_px: int) -> Image.Image:
    longest = max(image.size)
    if longest <= max_px:
        return image
    scale = max_px / longest
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.BILINEAR,
    )


def prepare(
    path: Path,
    photo_id: int,
    relpath: str,
    thumb_px: int = 320,
    thumb_quality: int = 82,
) -> Prepared | None:
    """Decode one photo into encoder-ready arrays plus thumbnail bytes.

    Returns ``None`` for anything unreadable — a corrupt file in the middle of a
    library must not abort the index.
    """
    try:
        with Image.open(path) as raw:
            # Phone photos are stored rotated with an EXIF flag. Without this the
            # encoders see sideways faces and the thumbnails render wrong.
            oriented = ImageOps.exif_transpose(raw)
            image = oriented.convert("RGB")
            width, height = image.size

            clip_rgb = np.asarray(_resize_crop(image, CLIP_PX), dtype=np.uint8)

            face_img = _downscale(image, FACE_MAX_PX)
            # DeepFace/OpenCV expect BGR channel order.
            face_bgr = np.asarray(face_img, dtype=np.uint8)[:, :, ::-1].copy()

            thumb = image.copy()
            thumb.thumbnail((thumb_px, thumb_px), Image.LANCZOS)
            thumb_bytes = _encode_jpeg(thumb, thumb_quality)
    except Exception as exc:  # noqa: BLE001 - unreadable photos are expected
        log.debug("could not prepare %s: %s", path, exc)
        return None

    return Prepared(
        photo_id=photo_id,
        relpath=relpath,
        width=width,
        height=height,
        clip_rgb=clip_rgb,
        face_bgr=face_bgr,
        thumb_bytes=thumb_bytes,
    )


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def scaled_box(
    box: tuple[int, int, int, int], from_size: tuple[int, int], to_size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Map a face box detected on the downscaled copy back to original pixels."""
    fw, fh = from_size
    tw, th = to_size
    if fw == 0 or fh == 0:
        return box
    sx, sy = tw / fw, th / fh
    x, y, w, h = box
    return (round(x * sx), round(y * sy), round(w * sx), round(h * sy))
