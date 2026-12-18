"""``scripts/build/sound_alikes.py``: the phone costs, the neighbours a small dictionary gives,
and a table written the same way twice."""

from __future__ import annotations

import gzip

import pytest

from scripts.build.sound_alikes import (
    MAX_DISTANCE,
    CmudictReader,
    PhoneCosts,
    SoundAlikeBuilder,
    TableWriter,
)

pytest.importorskip("numpy")

DICTIONARY = """\
pounce P AW1 N S
pounds P AW1 N D Z
pounds(2) P AW1 N Z
bounce B AW1 N S
pounced P AW1 N S T
been B IH1 N
town T AW1 N
point P OY1 N T
pints P AY1 N T S
lbs P AW1 N D Z
fucks F AH1 K S
pounse P AW1 N S # a homophone of pounce
rare R EH1 R
"""
ZIPF = {"pounce": 3.0, "pounds": 4.5, "bounce": 4.0, "pounced": 2.6, "been": 6.0, "town": 5.0,
        "point": 5.0, "pints": 3.0, "lbs": 4.0, "fucks": 3.0, "pounse": 2.6, "rare": 1.0}


def _builder() -> SoundAlikeBuilder:
    return SoundAlikeBuilder(CmudictReader.parse(DICTIONARY), lambda w: ZIPF.get(w, 0.0))


class TestPhoneCosts:
    @pytest.mark.parametrize(("a", "b", "cost"), [
        ("S", "Z", 0.3), ("T", "D", 0.3), ("M", "N", 0.4), ("P", "B", 0.3), ("S", "SH", 0.4),
        ("P", "K", 0.6), ("AW1", "AW0", 0.0), ("IY1", "IH1", 0.4)])
    def test_a_substitution_costs_by_features(self, a, b, cost):
        assert PhoneCosts().substitute(a, b) == pytest.approx(cost)
        assert PhoneCosts().substitute(b, a) == pytest.approx(cost)

    @pytest.mark.parametrize(("phone", "cost"), [("T", 0.5), ("D", 0.5), ("S", 0.7),
                                                 ("N", 0.8), ("K", 1.0), ("AH0", 0.7),
                                                 ("AW1", 1.0)])
    def test_an_insertion_or_deletion_costs_half_to_one(self, phone, cost):
        assert PhoneCosts.indel(phone) == pytest.approx(cost)

    def test_a_vowel_and_a_consonant_are_as_far_apart_as_it_gets(self):
        assert PhoneCosts().substitute("AA1", "T") == 1.0


class TestNeighbours:
    def test_pounce_s_close_neighbours_come_first_most_frequent_first(self):
        neighbours = _builder().neighbours("pounce")
        # pounds 0.3 (its second pronunciation), bounce 0.3, pounced 0.5; point 1.1 after.
        assert neighbours[:3] == ["pounds", "bounce", "pounced"]
        assert neighbours[3:] == ["point", "pints"]

    def test_further_than_the_limit_a_homophone_and_itself_are_never_neighbours(self):
        neighbours = _builder().neighbours("pounce")
        assert not {"been", "town", "pounse", "pounce"} & set(neighbours)

    def test_an_unsayable_or_offensive_word_is_never_offered(self):
        assert not {"lbs", "fucks"} & set(_builder().neighbours("pounce"))
        assert SoundAlikeBuilder.offerable("dickens") and SoundAlikeBuilder.offerable("grapes")
        assert not SoundAlikeBuilder.offerable("raped")

    def test_a_word_too_rare_is_no_key(self):
        assert "rare" not in _builder().table()

    def test_the_tiers_end_at_the_limit(self):
        assert SoundAlikeBuilder.tier(MAX_DISTANCE) == 2
        assert SoundAlikeBuilder.tier(0.3) == 0


class TestCmudictReader:
    def test_variants_join_their_word_and_comments_and_odd_words_are_dropped(self):
        entries = CmudictReader.parse("pounds P AW1 N D Z\npounds(2) P AW1 N Z # alt\n"
                                      "o'clock AH0 K L AA1 K\n\n")
        assert entries == {"pounds": [("P", "AW1", "N", "D", "Z"), ("P", "AW1", "N", "Z")]}


def test_the_same_table_is_written_byte_for_byte(tmp_path):
    table = {"pounce": ["pounds", "bounce"], "bounce": ["pounce"]}
    first = TableWriter.write(table, tmp_path / "a.tsv.gz")
    second = TableWriter.write(dict(reversed(list(table.items()))), tmp_path / "b.tsv.gz")
    assert first == second
    assert gzip.decompress((tmp_path / "a.tsv.gz").read_bytes()).decode() == (
        "bounce\tpounce\npounce\tpounds bounce\n")
