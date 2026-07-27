"""Semantic photo search over a local directory.

Face identity (DeepFace/Facenet512) fused with scene understanding (CLIP ViT-B-32)
so that a query like "Nihal at a beach" matches on both signals at once.
"""

import os
import sys

# DeepFace is built against the tf.keras 2.x API, which Keras 3 removed. TensorFlow
# only honours this when it is set before the first `import tensorflow`, so it has to
# live at package import time rather than inside the face encoder.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _make_stdio_unicode_safe() -> None:
    """Stop emoji in third-party logs from killing the process on Windows.

    DeepFace's logger prints emoji, and the default Windows console encoding is
    cp1252, which cannot represent them. The resulting UnicodeEncodeError is
    raised *inside* DeepFace's weight downloader, which catches it and re-raises
    it as "an exception occurred while downloading" — so a pure console-encoding
    problem masquerades as a network failure, with a misleading suggestion to
    download the weights by hand.

    Switching the streams to UTF-8 with replacement makes the emoji harmless.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        encoding = (getattr(stream, "encoding", "") or "").lower()
        if encoding.replace("-", "") not in {"utf8", "utf8mb4"}:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                # Redirected or closed stream; nothing to fix.
                pass


if sys.platform == "win32":
    _make_stdio_unicode_safe()
    # Applies to any subprocess we spawn, which inherits the console otherwise.
    os.environ.setdefault("PYTHONIOENCODING", "utf-8:replace")

__version__ = "0.1.0"
