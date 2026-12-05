"""A PUT /setup body, read against what the home serves now."""

from __future__ import annotations

import pytest

from omnia_infer.config import ManagedConfig
from omnia_infer.server.setup import SetupRefused, SetupRequest

CURRENT = ManagedConfig("cpu", "qwen", ("whisper",))


def test_an_omitted_key_keeps_the_current_choice_and_an_empty_one_clears_it():
    asked = SetupRequest.parse({"text": "", "load": False}, CURRENT)
    assert (asked.selection.mode, asked.selection.text, asked.selection.stt) == (
        "cpu", "", ("whisper",))
    assert asked.load is False


def test_repeated_speech_models_are_asked_for_once():
    assert SetupRequest.parse({"stt": ["a", "b", "a"]}, CURRENT).selection.stt == ("a", "b")


@pytest.mark.parametrize("body", [None, [], {"model": "x"}, {"mode": "fast"}, {"text": 3},
                                  {"stt": "a"}, {"stt": [""]}, {"load": "yes"}])
def test_anything_else_is_a_bad_request(body):
    with pytest.raises(SetupRefused) as refused:
        SetupRequest.parse(body, CURRENT)
    assert (refused.value.code, refused.value.status) == ("bad_request", 400)
