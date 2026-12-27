"""docs/architecture.md draws the classes as the code has them: where the boxes meet ("The flow"),
and the engines (§6.5).

After a change of these classes draw them anew: ``OMNIA_INFER_UPDATE_GOLDEN=1 python -m pytest
tests/architecture/test_drawings.py``.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path

import pytest

from omnia_infer.engines.registry import ENGINES
from tests.architecture.engine_drawing import EngineDrawing, HalvesDrawing
from tests.architecture.meeting_drawing import MeetingDrawing

DOCUMENT = Path(__file__).resolve().parents[2] / "docs" / "architecture.md"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"
#: A drawing's mark in the document -> what it is of.
DRAWINGS = {"meetings": MeetingDrawing,
            "halves": lambda: HalvesDrawing(ENGINES.get("faster_whisper")),
            "server": EngineDrawing.of_the_server, "workers": EngineDrawing.of_the_workers}


@pytest.mark.parametrize("name", DRAWINGS)
def test_the_document_shows_the_classes_there_are(name):
    text, now = DOCUMENT.read_text(encoding="utf-8"), DRAWINGS[name]().mermaid()
    place = re.compile(rf"(<!-- drawn from the code: {name} -->\n```mermaid\n)(.*?)(```\n)", re.S)
    (shown,) = place.findall(text)
    if UPDATE and shown[1] != now:
        DOCUMENT.write_text(place.sub(lambda m: m[1] + now + m[3], text), encoding="utf-8")
        return
    assert shown[1] == now, f"{DOCUMENT.name} is behind the code: see this module's docstring"


@pytest.mark.parametrize("asked", MeetingDrawing.ANSWERS)
def test_each_question_between_the_boxes_has_an_answer_here_and_one_over_a_line(asked):
    assert inspect.isabstract(asked)
    for answer in MeetingDrawing.ANSWERS[asked]:
        assert issubclass(answer, asked) and not inspect.isabstract(answer), answer


def test_a_parent_shows_what_it_leaves_open_and_an_engine_what_it_answers_otherwise():
    drawn = EngineDrawing.of_the_workers().mermaid()
    assert re.search(r'Synthesizer\["<b>Synthesizer</b><br/>tts/worker/base.py<br/>.*'
                     r"<i>to write: load, sample_rate, speak</i>", drawn)
    assert 'PiperSynthesizer(["<b>PiperSynthesizer</b>"])' in drawn
    assert re.search(r"<b>Wav2Vec2PhonemeRecogniser</b><br/>.*\bscore\b", drawn)
    assert "    Synthesizer --- PiperSynthesizer\n" in drawn
