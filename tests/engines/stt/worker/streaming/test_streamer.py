"""The streamer contract and how a recogniser picks one: ``auto`` the engine's measured choice,
``native`` its own (or the generic one, said), ``redecode`` always the generic one."""

from __future__ import annotations

import argparse

from omnia_infer.engines.stt.worker.recogniser import Recogniser
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.streaming.streamer import CHOICES, Streamer


class _Native(Streamer):
    def feed(self, samples):
        return "native"

    def close(self):
        pass


class _Plain(Recogniser):
    name = "plain"

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "Recogniser":
        return cls("/w")

    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None:
        pass

    def describe(self) -> str:
        return "cpu"

    def recognise(self, samples, request):
        raise AssertionError("not reached")


class _WithNative(_Plain):
    def native_streamer(self, language=None):
        return _Native(self)


class _PrefersRedecode(_WithNative):
    auto_streamer = "redecode"


def test_the_choices_are_auto_native_and_redecode():
    assert CHOICES == ("auto", "native", "redecode")


def test_auto_takes_the_native_one_unless_the_engine_measured_redecode_faster():
    assert isinstance(_WithNative("/w").streamer("auto"), _Native)
    assert isinstance(_PrefersRedecode("/w").streamer("auto"), RedecodeStreamer)
    assert isinstance(_PrefersRedecode("/w").streamer("native"), _Native)


def test_redecode_is_always_the_generic_one_with_its_language():
    streamer = _WithNative("/w").streamer("redecode", "en")
    assert isinstance(streamer, RedecodeStreamer) and streamer.language == "en"


def test_native_without_one_says_so_and_redecodes(capsys):
    assert isinstance(_Plain("/w").streamer("native"), RedecodeStreamer)
    assert "no native streamer" in capsys.readouterr().err
