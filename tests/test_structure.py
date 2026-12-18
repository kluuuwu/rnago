"""Tests of sequences, base-pair decoding and extended dot-bracket notation."""
import numpy as np
import pytest

from rnago import structure

from fakes import notation_pairs


def test_clean_sequence_and_norm():
    assert structure.clean_sequence("\ufeff acgu\tACGT\n") == "acguACGT"
    for bad, msg in ((None, "enter an RNA sequence"), ("  \t\n", "enter an RNA sequence"),
                     ("ACGU-1", "nucleotide letters only"), ("\u00df" * 5, "nucleotide letters only")):
        with pytest.raises(ValueError, match=msg):
            structure.clean_sequence(bad)
    seq, mask = structure.norm("acgtNRu")
    assert seq == "ACGUAAU"
    assert mask == [False, False, False, False, True, True, False]


def test_matching_decode_keeps_crossing_pairs_and_respects_boundaries():
    L = 20
    P = np.zeros((L + 4, L + 4), np.float32)  # larger than L to verify slicing to L
    P[0, 11] = 0.9
    P[4, 15] = 0.8
    P[2, 5] = 0.95        # span 3: rejected
    P[2, 6] = 0.5         # exact span 4 and exact threshold t: accepted
    P[15, 4] = 0.99       # lower triangle: ignored
    P[0, 21] = 0.99       # beyond L: ignored
    assert structure.decode_matching(P, 0.5, L) == {(1, 12), (5, 16), (3, 7)}
    assert structure.decode_matching(np.zeros((10, 10), np.float32), 0.5, 10) == set()


def test_matching_decode_takes_highest_scores_first_and_pairs_each_position_once():
    L = 12
    P = np.zeros((L, L), np.float32)
    P[2, 5] = 0.95    # spans three positions: not allowed
    P[0, 11] = 0.9
    P[0, 10] = 0.85   # would reuse position 1
    P[1, 10] = 0.8
    assert structure.decode_matching(P, 0.5, L) == {(1, 12), (2, 11)}


def test_helix_extension_adds_only_contiguous_runs_of_two_or_more():
    L = 30
    P = np.zeros((L, L), np.float32)
    P[0, 14] = 0.9
    P[9, 24] = 0.4
    P[10, 23] = 0.4
    P[11, 27] = 0.4    # isolated pair below main threshold: not added
    P[3, 7] = 0.4      # length-1 stub: next inward step (4, 6) has span 2 (< 4) and stops
    P[4, 6] = 0.4
    chosen = structure.decode_matching(P, 0.5, L)
    extended = structure.add_helices(chosen, P, 0.3)
    assert chosen == {(1, 15)}
    assert extended == {(1, 15), (10, 25), (11, 24)}
    assert structure.cross_only(extended) == {(1, 15), (10, 25), (11, 24)}


def test_cross_only_excludes_nested_pairs_and_accepts_iterators():
    pairs = [(1, 30), (2, 29), (5, 15), (10, 20)]
    assert structure.cross_only(iter(pairs)) == {(5, 15), (10, 20)}
    assert structure.cross_only(set()) == set()


def test_dot_bracket_round_trips_and_validates_inputs():
    assert structure.to_db(set(), 8) == "........"
    pairs = {(1, 20), (10, 30), (15, 40), (25, 50), (35, 55), (45, 58)}
    dot_bracket = structure.to_db(pairs, 60)
    assert len(dot_bracket) == 60 and notation_pairs(dot_bracket) == pairs
    # 30 mutually crossing pairs use all 30 bracket layers; 31 fails cleanly.
    thirty = {(i, i + 30) for i in range(1, 31)}
    assert notation_pairs(structure.to_db(thirty, 60)) == thirty
    with pytest.raises(ValueError, match="more bracket layers"):
        structure.to_db({(i, i + 31) for i in range(1, 32)}, 62)
    for bad in ({(0, 10)}, {(1, 20)}, {(5, 5)}, {(1, 10), (1, 12)}):
        with pytest.raises(ValueError):
            structure.to_db(bad, 15)
