"""Query splitting -- the piece that turns 'Nihal at a beach' into two searches."""

from ss.query import parse

NAMES = ["Nihal", "Anjali", "Nihal Gaddam", "Rose"]


def test_splits_name_from_scene():
    q = parse("Nihal at a beach", NAMES)
    assert q.people == ("Nihal",)
    # Filler words are kept: CLIP was trained on captions and reads a natural
    # phrase better than a bare keyword.
    assert q.scene == "at a beach"
    assert q.has_face and q.has_scene


def test_scene_only_when_no_name_matches():
    q = parse("sunset over mountains", NAMES)
    assert q.people == ()
    assert q.scene == "sunset over mountains"
    assert not q.has_face


def test_face_only_when_remainder_is_pure_filler():
    q = parse("photos of Nihal", NAMES)
    assert q.people == ("Nihal",)
    assert q.scene == ""
    assert q.has_face and not q.has_scene


def test_longest_name_wins():
    q = parse("Nihal Gaddam at a beach", NAMES)
    assert q.people == ("Nihal Gaddam",)
    assert q.scene == "at a beach"


def test_multiple_people():
    q = parse("Nihal and Anjali at dinner", NAMES)
    assert set(q.people) == {"Nihal", "Anjali"}
    assert "dinner" in q.scene


def test_matching_is_case_insensitive():
    assert parse("nihal at a beach", NAMES).people == ("Nihal",)
    assert parse("NIHAL", NAMES).people == ("Nihal",)


def test_name_is_matched_on_whole_tokens_only():
    # "Nihalasomething" must not match the person "Nihal".
    q = parse("nihalpur temple", NAMES)
    assert q.people == ()
    assert q.scene == "nihalpur temple"


def test_dismissed_names_keep_their_original_casing():
    # The UI echoes these back as chips, so "Rose" must not become "rose".
    q = parse("rose garden", NAMES, dismissed=["Rose"])
    assert q.dismissed == ("Rose",)


def test_canonical_name_recovers_catalog_spelling():
    from ss.query import canonical_name

    assert canonical_name("nihal", NAMES) == "Nihal"
    assert canonical_name("NIHAL", NAMES) == "Nihal"
    assert canonical_name("Unknown", NAMES) == "Unknown"


def test_dismissing_a_name_falls_back_to_scene_search():
    # The 'Rose' vs 'rose garden' collision: the parser does not guess, the UI
    # offers a chip and re-parses with the name dismissed.
    ambiguous = parse("rose garden", NAMES)
    assert ambiguous.people == ("Rose",)

    corrected = parse("rose garden", NAMES, dismissed=["Rose"])
    assert corrected.people == ()
    assert corrected.scene == "rose garden"


def test_empty_query_is_empty():
    assert parse("", NAMES).is_empty
    assert parse("   ", NAMES).is_empty


def test_no_known_names_is_pure_scene():
    q = parse("Nihal at a beach", [])
    assert q.people == ()
    assert q.scene == "Nihal at a beach"
