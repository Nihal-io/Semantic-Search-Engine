# Semantic Photo Search

Search a folder of photos the way you'd describe them out loud — `Nihal at a beach`
finds pictures that contain **both** that person's face and that kind of scene.

Point it at a directory. It builds an index inside that directory (a `.ss/` folder,
the way `git` uses `.git/`), then serves a Google-Photos-style grid with a search bar
at `localhost:8765`. Re-opening the same folder is instant — only new or changed
photos get encoded.

```bash
python -m ss "C:/Users/you/Pictures"
```

## How it works

Two independent signals, fused by rank:

| | model | what it answers |
|---|---|---|
| **Scene** | CLIP ViT-B-32 (`laion2b_s34b_b79k`) | "is this a beach?" |
| **Face** | DeepFace / Facenet512 + YuNet | "is this Nihal?" |

A query is split against the names you've labelled. `Nihal at a beach` becomes
person `Nihal` + scene `at a beach`; each half goes to its own retrieval backend,
and the two ranked lists are merged with **reciprocal rank fusion**:

```
RRF(photo) = Σ  w / (60 + rank_in_that_list)
```

Fusion works on rank, not raw score, because the two scales aren't comparable —
a strong CLIP text match sits around 0.25 cosine while a confident face match sits
around 0.85. Normalising one against the other would be guesswork; rank position
is directly comparable.

The face side applies a similarity floor and drops everything below it, rather than
ranking weak matches low. Without that, a striking beach photo of a stranger could
out-score a real match on the CLIP half alone.

### Naming people

Faces are clustered with DBSCAN (cosine, `min_samples=3`) after the first index.
DBSCAN is the right fit because the number of people is unknown up front and a real
library is full of one-off strangers — its noise label absorbs them instead of
forcing everyone into somebody's cluster. Open **People**, name a group once, and
every photo of that person becomes searchable by name. Photos added later skip
clustering entirely and are matched straight against known people.

### Pluggable retrieval

Both backends satisfy one protocol (`ss/providers/base.py`):

```python
class SearchProvider(Protocol):
    name: str
    def handles(self, query: ParsedQuery) -> bool: ...
    def search(self, query: ParsedQuery, k: int) -> list[Hit]: ...
```

`handles()` lets fusion skip a backend the query doesn't engage, so a scene-only
search isn't diluted by an empty face list. Vector storage sits behind its own
`VectorStore` protocol; the default does a brute-force cosine matmul, which at
personal-library scale is sub-millisecond and avoids an ANN index's build time,
recall loss, and extra dependency.

## The `.ss/` sidecar

```
.ss/
  meta.json        model ids + dims; a mismatch forces a rebuild
  catalog.sqlite   photos / faces / people
  clip.npy         float32 [N, 512], L2-normalised
  faces.npy        float32 [M, 512], L2-normalised
  thumbs/          320px JPEGs
```

A photo is re-encoded only when its `(mtime, size)` changes. Deletes are soft, so a
file that's moved away and back is revived rather than re-embedded. Indexing commits
as it goes — interrupt it and it resumes where it stopped.

Because `meta.json` records which models produced the vectors, swapping the CLIP
checkpoint invalidates the index instead of silently comparing embeddings from two
different spaces.

## CLI

```bash
python -m ss PATH                      # index if needed, then serve
python -m ss PATH --index-only         # build the index and exit
python -m ss PATH --query "Nihal at a beach"   # one search, print results
python -m ss PATH --reindex            # rebuild from scratch
python -m ss PATH --detector retinaface        # slower, better recall
```

## Performance

CPU-only, measured on a 16-core machine with no discrete GPU:

- **CLIP**: batched, fast enough to be a rounding error.
- **Faces**: ~0.5 s/photo — YuNet detection plus one Facenet512 pass per face.
  This dominates indexing.
- **Search**: milliseconds. Everything is a matmul over an in-memory matrix.
- **Warm start**: no model loads at all when nothing has changed.

Faces are detected on a copy downscaled to 1024px on the long edge; full resolution
costs linearly more time and finds nothing extra at portrait scale. `--detector
retinaface` roughly doubles recall on small and profile faces and costs about 10×
the time.

## Install

```bash
pip install deepface open_clip_torch scikit-learn fastapi uvicorn pillow opencv-python
```

On Windows, `tf-keras` is also required — DeepFace targets the `tf.keras` 2.x API
that Keras 3 removed. The package sets `TF_USE_LEGACY_KERAS=1` at import, before
TensorFlow loads.

Model weights (~600 MB CLIP, ~95 MB Facenet512) download on first run and are cached
in your user profile, not in `.ss/`.

## Tests

```bash
python -m pytest tests/ -q
```

Covers the pure logic — query splitting, RRF ranking, the incremental-scan diff, and
vector-store persistence. No model downloads, runs in well under a second.

## Known limitations

- **Unlabelled names fall through to scene search.** Only names already in the
  catalog are recognised as people, so `Priyanka at a beach` — before Priyanka has
  been named — searches for that whole string as scene text. It returns something,
  which can look like it worked.
- **Name/word collisions.** Someone named "Rose" makes `rose garden` ambiguous. The
  parser doesn't guess: it shows the detected name as a chip you can dismiss to
  re-run the query as pure text.
- **YuNet misses hard faces** — small, profile, or heavily occluded. Use
  `--detector retinaface` if recall matters more than indexing time.
- **HEIC isn't supported** without `pillow-heif` installed.
