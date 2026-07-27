"""Vector storage behind a swappable protocol.

The default :class:`NumpyStore` keeps embeddings in a growable `.npy` memmap and
answers queries with a brute-force matmul. For a personal library that is the
right call: at 50k photos a 512-dim cosine scan is a ~25M-element dot product,
well under a millisecond, with none of the build time, recall loss, or extra
dependency an ANN index would bring. The protocol is here so a FAISS-backed
store can replace it if a library ever outgrows that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

# Rows are allocated in blocks so the file is not resized on every single write.
GROWTH_BLOCK = 512


@runtime_checkable
class VectorStore(Protocol):
    """Fixed-width vectors addressed by integer row."""

    dim: int

    def put(self, row: int, vector: np.ndarray) -> None: ...

    def put_many(self, rows: list[int], vectors: np.ndarray) -> None: ...

    def get(self, row: int) -> np.ndarray: ...

    def similarities(self, query: np.ndarray) -> np.ndarray:
        """Cosine similarity of ``query`` against every allocated row."""
        ...

    def flush(self) -> None: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; cosine similarity then reduces to a dot product."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        norm = np.linalg.norm(x)
        return x / norm if norm > 0 else x
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return x / norms


class NumpyStore:
    """Append-mostly float32 matrix persisted as a `.npy` file.

    Every stored vector is L2-normalised on write, so :meth:`similarities` is a
    plain matrix-vector product rather than a normalised cosine each time.
    """

    def __init__(self, path: str | Path, dim: int):
        self.path = Path(path)
        self.dim = dim
        self._data: np.ndarray
        self._rows: int = 0
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                data = np.load(self.path, mmap_mode=None)
                if data.ndim == 2 and data.shape[1] == self.dim:
                    self._data = np.ascontiguousarray(data, dtype=np.float32)
                    self._rows = data.shape[0]
                    return
            except (OSError, ValueError):
                # Truncated or half-written file; rebuilding beats crashing.
                pass
        self._data = np.zeros((GROWTH_BLOCK, self.dim), dtype=np.float32)
        self._rows = 0

    @property
    def rows(self) -> int:
        return self._rows

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._data.shape[0]:
            return
        target = max(needed, self._data.shape[0] * 2, GROWTH_BLOCK)
        grown = np.zeros((target, self.dim), dtype=np.float32)
        grown[: self._data.shape[0]] = self._data
        self._data = grown

    def put(self, row: int, vector: np.ndarray) -> None:
        self._ensure_capacity(row + 1)
        self._data[row] = l2_normalize(np.asarray(vector, dtype=np.float32).ravel())
        self._rows = max(self._rows, row + 1)

    def put_many(self, rows: list[int], vectors: np.ndarray) -> None:
        if not rows:
            return
        vectors = l2_normalize(np.asarray(vectors, dtype=np.float32))
        self._ensure_capacity(max(rows) + 1)
        self._data[rows] = vectors
        self._rows = max(self._rows, max(rows) + 1)

    def get(self, row: int) -> np.ndarray:
        return self._data[row].copy()

    def take(self, rows: list[int]) -> np.ndarray:
        return self._data[rows].copy()

    def similarities(self, query: np.ndarray) -> np.ndarray:
        """Dot product against every allocated row. Empty store -> empty array."""
        if self._rows == 0:
            return np.zeros(0, dtype=np.float32)
        q = l2_normalize(np.asarray(query, dtype=np.float32).ravel())
        return self._data[: self._rows] @ q

    def max_similarities(self, queries: np.ndarray) -> np.ndarray:
        """Best similarity to any of ``queries``, per stored row.

        Used for identity matching, where a person is represented by several
        example faces and a row should score as well as its closest match.
        """
        if self._rows == 0:
            return np.zeros(0, dtype=np.float32)
        q = l2_normalize(np.atleast_2d(np.asarray(queries, dtype=np.float32)))
        return (self._data[: self._rows] @ q.T).max(axis=1)

    def flush(self) -> None:
        """Persist the used prefix, writing via a temp file so a crash mid-save
        cannot leave a corrupt `.npy` behind."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        # Write through an open handle: given a *path* without a .npy suffix,
        # np.save silently appends one and the rename target never exists.
        with open(tmp, "wb") as handle:
            np.save(handle, self._data[: self._rows])
        tmp.replace(self.path)
