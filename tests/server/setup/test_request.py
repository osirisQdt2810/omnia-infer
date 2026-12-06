"""A PUT /setup body, read against what the home serves now: 0.5's form (each model with its
mode), 0.4's (one mode for every model), and the two mixed."""

from __future__ import annotations

import pytest

from omnia_infer.config import ModelChoice
from omnia_infer.managed import Selection
from omnia_infer.server.setup import SetupRefused, SetupRequest

CURRENT = Selection.of_mode("cpu", "qwen", ("whisper",))


def _parse(body, current=CURRENT):
    return SetupRequest.parse(body, current).selection


class TestThe04Form:
    def test_an_omitted_key_keeps_the_current_choice_and_an_empty_one_clears_it(self):
        asked = SetupRequest.parse({"text": "", "load": False}, CURRENT)
        assert (asked.selection.mode, asked.selection.text, asked.selection.stt) == (
            "cpu", None, (ModelChoice("whisper", "cpu"),))
        assert asked.load is False

    def test_repeated_speech_models_are_asked_for_once(self):
        assert [c.model for c in _parse({"stt": ["a", "b", "a"]}).stt] == ["a", "b"]

    def test_a_mode_moves_every_model_to_it(self):
        selection = _parse({"mode": "gpu"})
        assert selection.text == ModelChoice("qwen", "gpu")
        assert selection.stt == (ModelChoice("whisper", "gpu"),)

    def test_a_model_named_alone_keeps_the_mode_its_kind_had(self):
        mixed = Selection(ModelChoice("qwen", "gpu"), (ModelChoice("whisper", "cpu"),))
        selection = _parse({"text": "gemma", "stt": ["whisper", "tiny"]}, mixed)
        assert selection.text == ModelChoice("gemma", "gpu")
        assert selection.stt == (ModelChoice("whisper", "cpu"), ModelChoice("tiny", "cpu"))

    def test_a_mode_with_no_model_is_the_homes_mode(self):
        selection = _parse({"mode": "gpu"}, Selection())
        assert (selection.choices, selection.mode) == ([], "gpu")


class TestThe05Form:
    def test_each_model_has_its_own_mode(self):
        selection = _parse({"text": {"model": "gemma", "mode": "gpu"},
                            "stt": [{"model": "turbo", "mode": "cpu"}]})
        assert selection.text == ModelChoice("gemma", "gpu")
        assert selection.stt == (ModelChoice("turbo", "cpu"),)
        assert selection.mode == "gpu"

    def test_a_model_without_its_mode_is_an_id_alone(self):
        assert _parse({"text": {"model": "gemma"}}).text == ModelChoice("gemma", "cpu")

    def test_it_mixes_with_the_04_form(self):
        """``mode`` moves the kept models and gives the ids theirs; an object keeps its own."""
        selection = _parse({"mode": "gpu", "text": {"model": "gemma", "mode": "cpu"}})
        assert selection.text == ModelChoice("gemma", "cpu")
        assert selection.stt == (ModelChoice("whisper", "gpu"),)

    def test_null_clears_and_an_image_may_only_be_cleared(self):
        selection = _parse({"text": None, "stt": None, "image": None})
        assert (selection.text, selection.stt) == (None, ())

    def test_the_same_speech_model_in_two_modes_is_a_bad_request(self):
        with pytest.raises(SetupRefused, match="chosen twice") as refused:
            _parse({"stt": [{"model": "a", "mode": "cpu"}, {"model": "a", "mode": "gpu"}]})
        assert refused.value.code == "bad_request"


def test_an_image_model_is_unavailable_on_a_managed_home():
    with pytest.raises(SetupRefused) as refused:
        _parse({"image": {"model": "sdxl-turbo", "mode": "gpu"}})
    assert (refused.value.code, refused.value.status) == ("unavailable", 400)


@pytest.mark.parametrize("body", [
    None, [], {"model": "x"}, {"mode": "fast"}, {"text": 3}, {"stt": "a"}, {"stt": [""]},
    {"load": "yes"}, {"text": {"mode": "gpu"}}, {"text": {"model": "x", "mode": "fast"}},
    {"text": {"model": "", "mode": "cpu"}}, {"stt": [{"model": "x", "bogus": 1}]}])
def test_anything_else_is_a_bad_request(body):
    with pytest.raises(SetupRefused) as refused:
        SetupRequest.parse(body, CURRENT)
    assert (refused.value.code, refused.value.status) == ("bad_request", 400)
