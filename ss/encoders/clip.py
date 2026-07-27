"""CLIP ViT-B-32: the scene-understanding half of the index.

Images and text land in the same 512-dim space, which is what lets a typed phrase
retrieve photos that were never tagged with anything.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from ..config import IndexConfig

log = logging.getLogger(__name__)


class ClipEncoder:
    """Lazily-loaded CLIP image and text encoder, pinned to CPU.

    Model loading is guarded by a lock because the indexer thread and an early
    search request can both reach for it at once on a cold start.
    """

    def __init__(self, config: IndexConfig | None = None):
        self.config = config or IndexConfig()
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._norm = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self.config.clip_dim

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import open_clip
            import torch

            # No CUDA on this machine, and torch defaults to a conservative
            # thread count; batched ViT-B-32 inference is the main cost of an
            # index, so let it use the cores that are actually there.
            torch.set_num_threads(max(1, (torch.get_num_threads() or 1)))

            log.info(
                "loading CLIP %s (%s)",
                self.config.clip_model,
                self.config.clip_pretrained,
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.config.clip_model, pretrained=self.config.clip_pretrained
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.config.clip_model)

    def preprocess(self, image) -> "np.ndarray":
        """Run the torchvision transform for one PIL image.

        Exposed separately so worker processes can do the resize/normalise work
        in parallel while the main process stays busy with inference.
        """
        self._ensure_loaded()
        return self._preprocess(image)

    def encode_images(self, images: list) -> np.ndarray:
        """Embed a batch of PIL images -> (len(images), 512), L2-normalised."""
        self._ensure_loaded()
        import torch

        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        batch = torch.stack([self._preprocess(img) for img in images])
        with torch.no_grad():
            features = self._model.encode_image(batch)
            features /= features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def _normalizer(self):
        """The Normalize transform from this checkpoint's own preprocessing.

        Read off the loaded pipeline rather than hardcoded, so a different
        pretrained tag with different statistics cannot silently skew embeddings.
        """
        if self._norm is None:
            from torchvision.transforms import Normalize

            for transform in reversed(self._preprocess.transforms):
                if isinstance(transform, Normalize):
                    self._norm = transform
                    break
            else:  # pragma: no cover - every CLIP transform ends in Normalize
                raise RuntimeError("CLIP preprocessing has no Normalize step")
        return self._norm

    def encode_prepared(self, arrays: list[np.ndarray]) -> np.ndarray:
        """Embed uint8 (224, 224, 3) RGB arrays -> (n, 512), L2-normalised.

        The resize and centre-crop have already happened on a worker thread
        (see :func:`ss.imageio.prepare`); this applies only the cheap
        scale-and-normalise before the forward pass.
        """
        self._ensure_loaded()
        import torch

        if not arrays:
            return np.zeros((0, self.dim), dtype=np.float32)

        stacked = np.stack(arrays).astype(np.float32) / 255.0
        batch = torch.from_numpy(stacked).permute(0, 3, 1, 2)  # NHWC -> NCHW
        batch = self._normalizer()(batch)

        with torch.no_grad():
            features = self._model.encode_image(batch)
            features /= features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Embed a search phrase -> (512,), L2-normalised."""
        self._ensure_loaded()
        import torch

        tokens = self._tokenizer([text])
        with torch.no_grad():
            features = self._model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)[0]
