"""``RapidOcrReader`` against a fake ``rapidocr``: pointed at the model's own files, never a
download; lines with their quadrilaterals and word boxes."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy
import pytest

from omnia_infer.engines.ocr.backends.rapidocr.worker.ppocr.reader import RapidOcrReader
from omnia_infer.engines.ocr.worker.layout.geometry import Box


class _Image:
    def convert(self, mode):
        assert mode == "RGB"
        return numpy.zeros((4, 4, 3), dtype=numpy.uint8)


class _Result:
    def __init__(self, boxes=None, txts=(), scores=(), word_results=()):
        self.boxes, self.txts, self.scores, self.word_results = (boxes, txts, scores,
                                                                 word_results)


@pytest.fixture
def fake_rapidocr(monkeypatch):
    built: list[dict] = []
    answers: list[_Result] = []

    class RapidOCR:
        def __init__(self, params):
            built.append(params)

        def __call__(self, image):
            assert image.shape == (4, 4, 3)
            return answers.pop(0)

    monkeypatch.setitem(sys.modules, "rapidocr", types.SimpleNamespace(RapidOCR=RapidOCR))
    return built, answers


@pytest.fixture
def model_dir(tmp_path) -> Path:
    for name in ("detector.onnx", "recognizer.onnx"):
        (tmp_path / name).write_bytes(b"onnx")
    return tmp_path


def test_it_loads_the_model_s_own_files(fake_rapidocr, model_dir):
    built, _answers = fake_rapidocr
    reader = RapidOcrReader("m", model_dir)
    assert not reader.loaded
    reader.load()
    assert reader.loaded
    assert built[0]["Det.model_path"] == str(model_dir / "detector.onnx")
    assert built[0]["Rec.model_path"] == str(model_dir / "recognizer.onnx")
    assert built[0]["Global.use_cls"] is False and built[0]["Global.return_word_box"] is True


def test_a_missing_file_stops_the_load(fake_rapidocr, tmp_path):
    with pytest.raises(FileNotFoundError, match="detector.onnx is not in"):
        RapidOcrReader("m", tmp_path).load()


def test_lines_carry_their_quad_and_words(fake_rapidocr, model_dir):
    _built, answers = fake_rapidocr
    quad = numpy.array([[10, 22], [110, 20], [110, 40], [10, 42]], dtype=numpy.float32)
    answers.append(_Result(boxes=numpy.array([quad]), txts=("serve soup",), scores=(0.9,),
                           word_results=((("serve", 0.95, [[10, 22], [60, 21], [60, 41],
                                                           [10, 42]]),
                                          ("soup", 0.85, [[70, 21], [110, 20], [110, 40],
                                                          [70, 41]])),)))
    reader = RapidOcrReader("m", model_dir)
    reader.load()
    (line,) = reader.read(_Image(), "en")
    assert line.text == "serve soup" and line.confidence == pytest.approx(0.9)
    assert line.box == Box(10, 20, 110, 42) and line.quad[1] == (110.0, 20.0)
    assert [(w.text, w.box, round(w.confidence, 2)) for w in line.words] == [
        ("serve", Box(10, 21, 60, 42), 0.95), ("soup", Box(70, 20, 110, 41), 0.85)]


def test_a_line_without_word_boxes_shares_its_own(fake_rapidocr, model_dir):
    _built, answers = fake_rapidocr
    quad = [[0, 0], [50, 0], [50, 10], [0, 10]]
    answers.append(_Result(boxes=numpy.array([quad]), txts=("a b",), scores=(0.5,),
                           word_results=((),)))
    reader = RapidOcrReader("m", model_dir)
    reader.load()
    (line,) = reader.read(_Image(), "en")
    assert [(w.text, w.box) for w in line.words] == [("a", Box(0, 0, 50, 10)),
                                                    ("b", Box(0, 0, 50, 10))]


def test_a_blank_page_has_no_line(fake_rapidocr, model_dir):
    _built, answers = fake_rapidocr
    answers.append(_Result())
    reader = RapidOcrReader("m", model_dir)
    reader.load()
    assert reader.read(_Image(), "en") == ()
