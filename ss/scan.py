"""Filesystem walk and change detection.

Deliberately free of any model or torch/tensorflow import: the diff is the part
worth unit-testing, and it should not cost a multi-second framework import to do so.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .config import IMAGE_SUFFIXES, MIN_FILE_BYTES, SIDECAR_NAME

# Directories that never hold library photos worth indexing.
SKIP_DIRS = frozenset({SIDECAR_NAME, ".git", ".svn", "__pycache__", "$RECYCLE.BIN"})


@dataclass
class Diff:
    """What changed on disk since the catalog was last written."""

    # (relpath, mtime, size) for files that are new or whose bytes changed.
    changed: list[tuple[str, float, int]] = field(default_factory=list)
    # Catalogued relpaths that are no longer on disk.
    missing: list[str] = field(default_factory=list)
    # Soft-deleted photos that are back on disk unchanged: clear the flag, keep
    # the embeddings. Re-encoding these would be pure waste.
    revived: list[str] = field(default_factory=list)
    unchanged: int = 0

    @property
    def has_work(self) -> bool:
        return bool(self.changed or self.missing or self.revived)


def walk_library(root: str | Path) -> Iterator[tuple[str, float, int]]:
    """Yield (relpath, mtime, size) for every plausible photo under ``root``.

    Relpaths use forward slashes so a catalog stays valid if the library is ever
    read on a different platform.
    """
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune in place so os.walk does not descend into them at all.
        dirnames[:] = [
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        ]
        for name in filenames:
            if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            full = Path(dirpath) / name
            try:
                stat = full.stat()
            except OSError:
                # Vanished mid-walk, or a permission hole. Not fatal.
                continue
            if stat.st_size < MIN_FILE_BYTES:
                continue
            rel = full.relative_to(root).as_posix()
            yield rel, stat.st_mtime, stat.st_size


def diff_against(
    disk: Iterator[tuple[str, float, int]],
    known: dict[str, tuple[int, float, int, int, int]],
) -> Diff:
    """Compare a disk walk against ``Catalog.signatures()``.

    A photo counts as changed when its mtime or size moved, or when it was
    catalogued but never successfully encoded (``vec_row < 0``) — that last case
    is what makes an interrupted index resume instead of silently skipping the
    photos it had already enumerated.

    A photo that is unchanged but flagged deleted is revived rather than counted
    as unchanged, otherwise the flag would never clear and the photo would stay
    invisible for as long as the sidecar lived.
    """
    result = Diff()
    seen: set[str] = set()

    for relpath, mtime, size in disk:
        seen.add(relpath)
        entry = known.get(relpath)
        if entry is None:
            result.changed.append((relpath, mtime, size))
            continue
        _id, known_mtime, known_size, vec_row, deleted = entry
        # mtime is a float from two different syscalls; compare with a tolerance
        # rather than exactly, or FAT/network volumes churn on every scan.
        same_bytes = known_size == size and abs(known_mtime - mtime) < 1e-6
        if not (same_bytes and vec_row >= 0):
            result.changed.append((relpath, mtime, size))
        elif deleted:
            result.revived.append(relpath)
        else:
            result.unchanged += 1

    result.missing = [
        rel for rel, entry in known.items() if rel not in seen and not entry[4]
    ]
    return result


def scan(root: str | Path, known: dict[str, tuple[int, float, int, int, int]]) -> Diff:
    return diff_against(walk_library(root), known)
