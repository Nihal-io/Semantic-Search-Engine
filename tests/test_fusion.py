"""Reciprocal rank fusion behaviour."""

from ss.fusion import reciprocal_rank_fusion
from ss.providers.base import Hit


def ranked(*photo_ids):
    # Descending scores; only the order matters to RRF.
    return [Hit(pid, 1.0 - i * 0.01) for i, pid in enumerate(photo_ids)]


def test_topping_one_list_beats_being_middling_in_both():
    # Worth pinning down because the intuition runs the other way. All three
    # photos here have the same rank sum (4), but 1/x is convex, so a 1st+3rd
    # split scores above 2nd+2nd: 1/61 + 1/63 > 2/62. RRF rewards being
    # somebody's top result more than being everybody's second choice.
    fused = reciprocal_rank_fusion(
        {"scene": ranked(1, 7, 9), "face": ranked(9, 7, 1)}
    )
    assert fused[-1].photo_id == 7
    assert {fused[0].photo_id, fused[1].photo_id} == {1, 9}


def test_agreement_outranks_a_single_strong_signal():
    fused = reciprocal_rank_fusion(
        {"scene": ranked(10, 20), "face": ranked(20, 30)}
    )
    # 20 appears in both lists; 10 tops one list but is absent from the other.
    assert fused[0].photo_id == 20


def test_single_provider_preserves_its_own_order():
    fused = reciprocal_rank_fusion({"scene": ranked(5, 3, 8)})
    assert [h.photo_id for h in fused] == [5, 3, 8]


def test_empty_provider_does_not_dilute():
    with_empty = reciprocal_rank_fusion({"scene": ranked(1, 2, 3), "face": []})
    alone = reciprocal_rank_fusion({"scene": ranked(1, 2, 3)})
    assert [h.photo_id for h in with_empty] == [h.photo_id for h in alone]
    assert [h.score for h in with_empty] == [h.score for h in alone]


def test_ranks_are_reported_per_provider():
    fused = reciprocal_rank_fusion({"scene": ranked(1, 2), "face": ranked(2, 1)})
    by_id = {h.photo_id: h.ranks for h in fused}
    assert by_id[1] == {"scene": 1, "face": 2}
    assert by_id[2] == {"scene": 2, "face": 1}


def test_weights_shift_the_balance():
    base = reciprocal_rank_fusion({"scene": ranked(1, 2), "face": ranked(2, 1)})
    assert base[0].photo_id == 1  # tie on score, broken by lower photo id

    weighted = reciprocal_rank_fusion(
        {"scene": ranked(1, 2), "face": ranked(2, 1)},
        weights={"scene": 0.2, "face": 1.0},
    )
    assert weighted[0].photo_id == 2


def test_zero_weight_excludes_a_provider():
    fused = reciprocal_rank_fusion(
        {"scene": ranked(1, 2, 3), "face": ranked(9)},
        weights={"face": 0.0},
    )
    assert 9 not in [h.photo_id for h in fused]


def test_limit_truncates():
    fused = reciprocal_rank_fusion({"scene": ranked(1, 2, 3, 4, 5)}, limit=2)
    assert len(fused) == 2


def test_ordering_is_stable_for_tied_scores():
    a = reciprocal_rank_fusion({"scene": ranked(3, 1), "face": ranked(1, 3)})
    b = reciprocal_rank_fusion({"face": ranked(1, 3), "scene": ranked(3, 1)})
    assert [h.photo_id for h in a] == [h.photo_id for h in b]
