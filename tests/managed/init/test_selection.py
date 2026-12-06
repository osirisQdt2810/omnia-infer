"""What a managed home serves: each model in its own mode, and how a change applies to it."""

from __future__ import annotations

import pytest

from omnia_infer.config import ManagedConfig, ModelChoice
from omnia_infer.managed import Selection

TEXT, STT = ModelChoice("gemma", "gpu"), ModelChoice("turbo", "cpu")
MIXED = Selection(TEXT, (STT,))


class TestTheMode:
    def test_any_model_in_gpu_mode_makes_it_gpu(self):
        assert MIXED.mode == "gpu"
        assert Selection(None, (STT,)).mode == "cpu"

    def test_with_no_model_it_is_the_idle_mode(self):
        assert Selection(idle_mode="gpu").mode == "gpu"
        assert Selection().mode == "cpu"

    def test_its_modes_name_the_kind_each_was_chosen_for(self):
        assert MIXED.modes() == [("text", "gpu"), ("stt", "cpu"), ("", "gpu")]
        assert Selection(idle_mode="gpu").modes() == [("", "gpu")]


class TestAChange:
    def test_nothing_given_keeps_everything(self):
        assert MIXED.changed() == MIXED

    def test_a_mode_alone_moves_every_model(self):
        moved = MIXED.changed(mode="cpu")
        assert (moved.text, moved.stt, moved.idle_mode) == (
            ModelChoice("gemma", "cpu"), (ModelChoice("turbo", "cpu"),), "cpu")

    def test_an_id_alone_keeps_its_kinds_mode(self):
        changed = MIXED.changed(text="qwen", stt=["turbo", "small"])
        assert changed.text == ModelChoice("qwen", "gpu")
        assert changed.stt == (STT, ModelChoice("small", "cpu"))

    def test_with_none_of_its_kind_an_id_takes_the_selections_mode(self):
        assert Selection(None, (STT,)).changed(text="qwen").text == ModelChoice("qwen", "cpu")

    def test_a_choice_is_taken_as_it_is_and_empty_clears(self):
        changed = MIXED.changed(mode="gpu", text="", stt=[ModelChoice("turbo", "cpu")])
        assert (changed.text, changed.stt) == (None, (STT,))

    def test_the_same_speech_model_in_two_modes_is_refused(self):
        with pytest.raises(ValueError, match="chosen twice, in cpu and gpu mode"):
            MIXED.changed(stt=["turbo", ModelChoice("turbo", "gpu")])


def test_0_4s_selection_is_every_model_in_one_mode():
    assert Selection.of_mode("gpu", "gemma", ("turbo", "turbo")) == Selection(
        ModelChoice("gemma", "gpu"), (ModelChoice("turbo", "gpu"),), "gpu")


def test_it_round_trips_through_the_managed_table():
    managed = MIXED.managed(shared=True)
    assert managed == ManagedConfig(TEXT, (STT,), shared=True)
    assert Selection.of(managed, "gpu") == Selection(TEXT, (STT,), "gpu")


def test_a_job_shows_it_in_both_shapes():
    assert MIXED.to_dict() == {"mode": "gpu", "text": "gemma", "stt": ["turbo"],
                               "choices": {"text": {"model": "gemma", "mode": "gpu"},
                                           "stt": [{"model": "turbo", "mode": "cpu"}]}}
