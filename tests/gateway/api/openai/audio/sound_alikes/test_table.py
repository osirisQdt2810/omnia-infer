"""``SoundAlikeTable``: the shipped table read once, and a word's neighbours from it."""

from __future__ import annotations

import gzip

from omnia_infer.gateway.api.openai.audio.sound_alikes.table import TABLE, SoundAlikeTable


def _table(tmp_path, text: str):
    path = tmp_path / "en.tsv.gz"
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    return SoundAlikeTable(path)


class TestNeighbours:
    def test_a_word_s_neighbours_in_the_table_s_order_up_to_the_limit(self, tmp_path):
        table = _table(tmp_path, "pounce\tpounds bounce pounced bounced\n")
        assert table.neighbours("Pounce ", 3).neighbours == ("pounds", "bounce", "pounced")
        assert table.neighbours("pounce", 1).neighbours == ("pounds",)

    def test_the_limit_is_kept_between_one_and_eight(self, tmp_path):
        table = _table(tmp_path, "a\t" + " ".join(f"w{i}" for i in range(10)) + "\n")
        assert len(table.neighbours("a", 0).neighbours) == 1
        assert len(table.neighbours("a", 99).neighbours) == 8

    def test_an_unknown_word_a_phrase_or_another_language_has_none(self, tmp_path):
        table = _table(tmp_path, "pounce\tpounds\n")
        assert table.neighbours("lobster").neighbours == ()
        assert table.neighbours("pounce on").neighbours == ()
        assert table.neighbours("pounce", language="vi").neighbours == ()
        assert table.neighbours("pounce", language="en-GB").neighbours == ("pounds",)

    def test_a_missing_table_has_no_neighbours(self, tmp_path):
        assert SoundAlikeTable(tmp_path / "none.tsv.gz").neighbours("pounce").neighbours == ()


def test_the_shipped_table_holds_the_documented_example():
    """pounce -> pounds, bounce, pounced: the close neighbours a one-phoneme edit misses."""
    assert TABLE.is_file()
    assert SoundAlikeTable().neighbours("pounce", 3).neighbours == (
        "pounds", "bounce", "pounced")
