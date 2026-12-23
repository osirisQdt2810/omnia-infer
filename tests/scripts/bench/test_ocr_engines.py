"""``scripts/bench/ocr_engines.py``: the scores, a bench over fake engines and made-up pages,
the table, and (where Pillow is) the page maker."""

from __future__ import annotations

import dataclasses
import json

import pytest

from scripts.bench import ocr_engines as bench


class TestTextScore:
    @pytest.mark.parametrize("heard, truth, rate", [
        ("It is a truth", "It is a truth", 0.0),
        ("It is a\ntruth", "It  is a truth", 0.0),  # whitespace collapsed
        ("It is a trutb", "It is a truth", 1 / 13),
        ("", "", 0.0), ("noise", "", 1.0),
    ])
    def test_the_character_error_rate(self, heard, truth, rate):
        assert bench.TextScore.cer(heard, truth) == pytest.approx(rate)

    def test_the_word_error_rate_counts_a_wrong_order(self):
        assert bench.TextScore.wer("b a", "a b") == 1.0
        assert bench.TextScore.wer("a b c", "a b c") == 0.0
        assert bench.TextScore.wer("", "") == 0.0

    def test_paragraphs_are_split_by_a_blank_line(self):
        assert bench.TextScore.paragraphs("one\ntwo\n\nthree\n\n\n") == 2


class _Fake(bench.Candidate):
    def __init__(self, name, text="CHAPTER I", missing=""):
        self.name, self.label, self._text, self.missing = name, name.upper(), text, missing
        self.loads = 0

    def available(self):
        return self.missing

    def load(self):
        self.loads += 1

    def text(self, page):
        return self._text


PAGES = [bench.Page("1col-clean", None, "CHAPTER I\nIt is"),
         bench.Page("2col-scan", None, "CHAPTER I")]


def test_a_bench_scores_every_page_and_skips_what_cannot_run(capsys):
    good, missing = _Fake("good"), _Fake("gone", missing="no tesseract command")
    rows = bench.Bench([good, missing], PAGES, runs=2).run()
    assert good.loads == 1 and [r.page for r in rows] == ["1col-clean", "2col-scan"]
    assert rows[1].cer == 0.0 and rows[0].wer == pytest.approx(2 / 4)
    assert (rows[0].paragraphs, rows[0].expected) == (1, 2)
    assert "skipped gone: no tesseract command" in capsys.readouterr().err


def test_the_table_has_a_row_per_page_and_each_engine_s_mean():
    rows = [bench.Row("a", "A", "p1", 0.01, 0.02, 1.0, 2, 2),
            bench.Row("a", "A", "p2", 0.03, 0.04, 3.0, 1, 2)]
    table = bench.Bench.table(rows).splitlines()
    assert table[2] == "| A | p1 | 1.00% | 2.00% | 2/2 | 1.00 |"
    assert table[-1] == "| **A** | mean | 2.00% | 3.00% | 3/4 | 2.00 |"


def test_the_candidates_by_name():
    made = bench.candidates(["tesseract", "doctr", "rapidocr"], bench.Path("/w"))
    assert [type(c).__name__ for c in made] == ["TesseractCli", "DoctrOnnx", "ShippedReader"]
    assert made[2].reader.model_dir == bench.Path("/w")


def test_an_earlier_run_s_table_is_rendered_again(tmp_path, capsys):
    path = tmp_path / "ocr.json"
    path.write_text(json.dumps([dataclasses.asdict(bench.Row("a", "A", "p", 0, 0, 1.0, 1, 1))]))
    assert bench.main(["--json", str(path)]) == 0
    assert "| A | p | 0.00% | 0.00% | 1/1 | 1.00 |" in capsys.readouterr().out


def test_the_pages_hold_their_text_in_reading_order():
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    pages = {page.name: page for page in bench.PageMaker().pages()}
    assert sorted(pages) == ["1col-clean", "1col-hard", "1col-scan", "2col-clean", "2col-hard",
                             "2col-scan"]
    assert pages["2col-scan"].truth.splitlines()[0] == "CHAPTER I"
    assert pages["2col-scan"].truth.splitlines()[-1] == "7"
    assert pages["1col-clean"].image.size == (1700, 2200)
    assert pages["1col-hard"].image.size == (850, 1100)
