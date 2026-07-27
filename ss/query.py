"""Split a natural query into a face part and a scene part.

"Nihal at a beach" has to become person=Nihal + scene="at a beach" before either
retrieval path can run. The split is deterministic and driven purely by the set of
names the user has already labelled -- no LLM, no NER model, nothing to download.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)

# Words that carry no scene meaning on their own. Used only to decide whether the
# leftover text is worth sending to CLIP -- they are never stripped from a
# remainder that also contains real content words, because CLIP was trained on
# natural captions and reads "at a beach" better than "beach".
FILLER = frozenset(
    {
        "a", "an", "the", "at", "in", "on", "of", "with", "and", "to", "from",
        "is", "are", "was", "were", "be", "being", "been",
        "photo", "photos", "picture", "pictures", "pic", "pics",
        "image", "images", "shot", "shots", "snap", "snaps",
        "show", "find", "search", "get", "give", "me", "my", "all", "any",
        "some", "that", "this", "those", "these", "where", "when", "who",
    }
)


@dataclass(frozen=True)
class ParsedQuery:
    """The result of splitting a raw query."""

    raw: str
    people: tuple[str, ...]
    scene: str
    # Names that were recognised but deliberately turned off by the caller.
    dismissed: tuple[str, ...] = ()

    @property
    def has_face(self) -> bool:
        return bool(self.people)

    @property
    def has_scene(self) -> bool:
        return bool(self.scene.strip())

    @property
    def is_empty(self) -> bool:
        return not self.has_face and not self.has_scene

    def describe(self) -> str:
        parts = []
        if self.people:
            parts.append("people=" + "+".join(self.people))
        if self.has_scene:
            parts.append(f"scene={self.scene!r}")
        return " ".join(parts) or "<empty>"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _name_key(name: str) -> tuple[str, ...]:
    return tuple(t.lower() for t in _tokenize(name))


def parse(
    raw: str,
    known_names: list[str],
    dismissed: list[str] | None = None,
) -> ParsedQuery:
    """Extract known person names from ``raw``; the rest becomes the scene query.

    Multi-word names are matched greedily longest-first, so a library containing
    both "Nihal" and "Nihal Gaddam" resolves the longer name when both would fit.

    ``dismissed`` holds names the user has explicitly rejected for this query via
    the UI chip. They are excluded from matching, which is how an ambiguous name
    like "Rose" in "rose garden" gets corrected -- the caller re-runs the parse
    with the name dismissed rather than the parser trying to guess intent.
    """
    # Compare case-insensitively but keep what the caller passed, so the UI can
    # echo "Rose" back rather than a lowercased "rose".
    dismissed = list(dismissed or [])
    dismissed_keys = {d.lower() for d in dismissed}
    tokens = _tokenize(raw)
    lowered = [t.lower() for t in tokens]

    candidates = [
        (key, name)
        for name in known_names
        if (key := _name_key(name)) and name.lower() not in dismissed_keys
    ]
    # Longest first so "Nihal Gaddam" wins over "Nihal" at the same position.
    candidates.sort(key=lambda kv: len(kv[0]), reverse=True)

    matched: list[str] = []
    consumed = [False] * len(tokens)

    i = 0
    while i < len(tokens):
        for key, name in candidates:
            n = len(key)
            if i + n <= len(tokens) and tuple(lowered[i : i + n]) == key:
                if name not in matched:
                    matched.append(name)
                for j in range(i, i + n):
                    consumed[j] = True
                i += n
                break
        else:
            i += 1

    remainder = [tokens[k] for k in range(len(tokens)) if not consumed[k]]

    # If nothing but filler survives ("photos of Nihal" -> "photos of"), there is
    # no scene intent and CLIP would just add noise to the ranking.
    if remainder and all(t.lower() in FILLER for t in remainder):
        remainder = []

    return ParsedQuery(
        raw=raw,
        people=tuple(matched),
        scene=" ".join(remainder).strip(),
        dismissed=tuple(dismissed),
    )


def canonical_name(name: str, known_names: list[str]) -> str:
    """Return ``name`` as it is spelled in the catalog, if it is known there."""
    lowered = name.lower()
    for known in known_names:
        if known.lower() == lowered:
            return known
    return name
