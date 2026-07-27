"""Incremental change detection -- the reason a warm start is instant."""

from ss.catalog import Catalog
from ss.config import MIN_FILE_BYTES, Paths
from ss.scan import diff_against, scan, walk_library

BIG = b"x" * (MIN_FILE_BYTES + 1)


def make_photo(path, content=BIG):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_walk_finds_images_and_skips_the_sidecar(tmp_path):
    make_photo(tmp_path / "a.jpg")
    make_photo(tmp_path / "nested" / "b.png")
    make_photo(tmp_path / ".ss" / "thumbs" / "c.jpg")
    make_photo(tmp_path / "notes.txt")

    found = {rel for rel, _, _ in walk_library(tmp_path)}
    assert found == {"a.jpg", "nested/b.png"}


def test_walk_skips_tiny_files(tmp_path):
    make_photo(tmp_path / "real.jpg")
    make_photo(tmp_path / "icon.png", content=b"tiny")

    found = {rel for rel, _, _ in walk_library(tmp_path)}
    assert found == {"real.jpg"}


def test_relpaths_use_forward_slashes(tmp_path):
    make_photo(tmp_path / "deep" / "deeper" / "x.jpg")
    rel = next(iter(walk_library(tmp_path)))[0]
    assert rel == "deep/deeper/x.jpg"


def test_everything_is_new_on_first_scan(tmp_path):
    make_photo(tmp_path / "a.jpg")
    make_photo(tmp_path / "b.jpg")

    d = scan(tmp_path, {})
    assert len(d.changed) == 2
    assert d.unchanged == 0
    assert d.has_work


def test_encoded_and_untouched_photos_are_skipped(tmp_path):
    make_photo(tmp_path / "a.jpg")
    rel, mtime, size = next(iter(walk_library(tmp_path)))

    known = {rel: (1, mtime, size, 0, 0)}  # vec_row 0 == already encoded
    d = scan(tmp_path, known)

    assert d.changed == []
    assert d.unchanged == 1
    assert not d.has_work


def test_catalogued_but_unencoded_photo_is_retried(tmp_path):
    # This is what makes an interrupted index resume rather than skip the
    # photos it had already enumerated but not yet embedded.
    make_photo(tmp_path / "a.jpg")
    rel, mtime, size = next(iter(walk_library(tmp_path)))

    known = {rel: (1, mtime, size, -1, 0)}  # vec_row -1 == never encoded
    d = scan(tmp_path, known)

    assert [c[0] for c in d.changed] == [rel]
    assert d.unchanged == 0


def test_modified_photo_is_reencoded(tmp_path):
    make_photo(tmp_path / "a.jpg")
    rel, mtime, size = next(iter(walk_library(tmp_path)))

    # Same mtime, different size -> the bytes changed.
    known = {rel: (1, mtime, size + 99, 0, 0)}
    assert [c[0] for c in scan(tmp_path, known).changed] == [rel]


def test_deleted_photo_is_reported_missing(tmp_path):
    make_photo(tmp_path / "a.jpg")
    known = {
        "a.jpg": (1, 0.0, 0, -1, 0),
        "gone.jpg": (2, 123.0, 4096, 0, 0),
    }
    d = scan(tmp_path, known)
    assert d.missing == ["gone.jpg"]


def test_already_tombstoned_photo_is_not_reported_again(tmp_path):
    # Otherwise every scan re-reports the same absent files and has_work is
    # never False, so a warm start would never be quiet.
    known = {"gone.jpg": (1, 123.0, 4096, 0, 1)}
    d = scan(tmp_path, known)
    assert d.missing == []
    assert not d.has_work


def test_unchanged_but_tombstoned_photo_is_revived_not_reencoded(tmp_path):
    make_photo(tmp_path / "a.jpg")
    rel, mtime, size = next(iter(walk_library(tmp_path)))

    known = {rel: (1, mtime, size, 7, 1)}  # encoded at row 7, but flagged deleted
    d = scan(tmp_path, known)

    assert d.revived == [rel]
    assert d.changed == []  # the embedding at row 7 is still valid
    assert d.has_work


def test_mtime_float_jitter_does_not_force_reencode():
    known = {"a.jpg": (1, 1000.0000000001, 500, 0, 0)}
    d = diff_against(iter([("a.jpg", 1000.0, 500)]), known)
    assert d.changed == []
    assert d.unchanged == 1


def test_catalog_roundtrip_marks_work_done(tmp_path):
    make_photo(tmp_path / "a.jpg")
    make_photo(tmp_path / "b.jpg")

    paths = Paths.for_root(tmp_path)
    paths.ensure()
    cat = Catalog(paths.catalog)

    first = scan(paths.root, cat.signatures())
    cat.add_photos(first.changed)
    assert len(cat.pending_photos()) == 2

    # Simulate encoding finishing for both photos.
    for i, photo in enumerate(cat.pending_photos()):
        cat.finish_photo(photo.id, vec_row=i, width=10, height=10)

    second = scan(paths.root, cat.signatures())
    assert not second.has_work
    assert second.unchanged == 2
    assert cat.live_photo_count() == 2


def test_returning_file_is_revived_not_duplicated(tmp_path):
    make_photo(tmp_path / "a.jpg")
    paths = Paths.for_root(tmp_path)
    paths.ensure()
    cat = Catalog(paths.catalog)

    cat.add_photos(scan(paths.root, cat.signatures()).changed)
    original_id = cat.pending_photos()[0].id
    cat.finish_photo(original_id, vec_row=0, width=10, height=10)

    cat.mark_deleted(["a.jpg"])
    assert cat.live_photo_count() == 0

    d = scan(paths.root, cat.signatures())
    cat.add_photos(d.changed)
    cat.revive(d.revived)

    # Same row id, still encoded, and never queued for a redundant re-encode.
    assert cat.live_photo_count() == 1
    assert cat.pending_photos() == []
    assert list(cat.signatures())[0] == "a.jpg"
    assert cat.signatures()["a.jpg"][0] == original_id
