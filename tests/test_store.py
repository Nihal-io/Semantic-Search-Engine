"""Vector store: normalisation, growth, and surviving a round trip to disk."""

import numpy as np
import pytest

from ss.store import NumpyStore, l2_normalize


def test_vectors_are_normalised_on_write(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=4)
    store.put(0, np.array([3.0, 0.0, 0.0, 0.0]))
    assert np.isclose(np.linalg.norm(store.get(0)), 1.0)
    assert np.allclose(store.get(0), [1.0, 0.0, 0.0, 0.0])


def test_similarity_is_cosine(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=3)
    store.put(0, np.array([1.0, 0.0, 0.0]))
    store.put(1, np.array([0.0, 1.0, 0.0]))
    store.put(2, np.array([1.0, 1.0, 0.0]))

    sims = store.similarities(np.array([2.0, 0.0, 0.0]))  # unnormalised query
    assert np.isclose(sims[0], 1.0)
    assert np.isclose(sims[1], 0.0)
    assert np.isclose(sims[2], 1 / np.sqrt(2))


def test_max_similarities_takes_the_best_exemplar(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=3)
    store.put(0, np.array([1.0, 0.0, 0.0]))
    store.put(1, np.array([0.0, 1.0, 0.0]))

    exemplars = np.array([[0.0, 1.0, 0.0], [0.9, 0.1, 0.0]])
    sims = store.max_similarities(exemplars)
    # Row 0 is close to the second exemplar, row 1 matches the first exactly.
    assert sims[0] > 0.9
    assert np.isclose(sims[1], 1.0)


def test_persists_across_reopen(tmp_path):
    # Regression: np.save appends ".npy" to a path that lacks it, so writing to
    # "clip.npy.tmp" produced "clip.npy.tmp.npy" and the rename target was
    # never created -- every index ended by failing to save its vectors.
    path = tmp_path / "clip.npy"
    store = NumpyStore(path, dim=4)
    store.put(0, np.array([1.0, 2.0, 3.0, 4.0]))
    store.put(1, np.array([4.0, 3.0, 2.0, 1.0]))
    store.flush()

    assert path.is_file()
    assert not (tmp_path / "clip.npy.tmp").exists()
    assert not (tmp_path / "clip.npy.tmp.npy").exists()

    reopened = NumpyStore(path, dim=4)
    assert reopened.rows == 2
    assert np.allclose(reopened.get(0), l2_normalize(np.array([1.0, 2.0, 3.0, 4.0])))
    assert np.allclose(reopened.get(1), l2_normalize(np.array([4.0, 3.0, 2.0, 1.0])))


def test_grows_past_the_initial_block(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=2)
    for row in range(1500):  # GROWTH_BLOCK is 512
        store.put(row, np.array([float(row + 1), 1.0]))
    assert store.rows == 1500
    store.flush()
    assert NumpyStore(tmp_path / "v.npy", dim=2).rows == 1500


def test_put_many_matches_put(tmp_path):
    a = NumpyStore(tmp_path / "a.npy", dim=3)
    b = NumpyStore(tmp_path / "b.npy", dim=3)
    vectors = np.array([[1.0, 2.0, 3.0], [0.0, 5.0, 0.0]])

    a.put_many([0, 1], vectors)
    for row, vector in enumerate(vectors):
        b.put(row, vector)

    assert np.allclose(a.take([0, 1]), b.take([0, 1]))


def test_empty_store_answers_without_crashing(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=4)
    assert store.rows == 0
    assert store.similarities(np.ones(4)).size == 0
    assert store.max_similarities(np.ones((2, 4))).size == 0


def test_corrupt_file_is_discarded_not_fatal(tmp_path):
    path = tmp_path / "v.npy"
    path.write_bytes(b"this is not a numpy file")
    store = NumpyStore(path, dim=4)  # must not raise
    assert store.rows == 0


def test_dimension_mismatch_on_disk_is_discarded(tmp_path):
    path = tmp_path / "v.npy"
    with open(path, "wb") as fh:
        np.save(fh, np.zeros((3, 8), dtype=np.float32))
    store = NumpyStore(path, dim=4)  # 8-dim file, 4-dim store
    assert store.rows == 0


def test_zero_vector_does_not_produce_nan(tmp_path):
    store = NumpyStore(tmp_path / "v.npy", dim=3)
    store.put(0, np.zeros(3))
    assert not np.isnan(store.get(0)).any()
