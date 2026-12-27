"""``StreamSessions``: a live transcription's calls on the speech worker (1.5, D50): open, feed
(the text so far, the audio received, where the voice was last heard), finish (the whole
utterance decoded again), cancel, and every refusal."""

from __future__ import annotations

import numpy
import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE as RATE
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.streaming.sessions import (
    IDLE_SECONDS,
    MAX_SESSIONS,
    StreamSessions,
)
from omnia_infer.engines.stt.worker.transcription import Transcriber
from omnia_infer.engines.worker.server import RequestError
from tests.engines.stt.recognisers import FakeRecogniser


class _Streamer(Streamer):
    def __init__(self, recogniser, language):
        super().__init__(recogniser)
        self.language = language
        self.fed: list[int] = []
        self.closed = False

    def feed(self, samples):
        self.fed.append(len(samples))
        return f"{sum(self.fed)} samples"

    def close(self):
        self.closed = True


class _Recogniser(FakeRecogniser):
    """Has a live decoder of its own."""

    def __init__(self, model_id="parakeet-tdt-0.6b-v2", **told):
        super().__init__(model_id, **told)
        self.streamers: list[_Streamer] = []
        self.heard: list[int] = []

    def native_streamer(self, language=None):
        self.streamers.append(_Streamer(self, language))
        return self.streamers[-1]

    def recognise(self, samples, request):
        self.heard.append(len(samples))
        return super().recognise(samples, request)


def _form(op, session="s1", pcm=b"", **fields):
    values = {"op": [op], "session": [session], **{k: [str(v)] for k, v in fields.items()}}
    return MultipartForm(values, {"file": pcm} if pcm else {})


def _pcm(seconds, level=0.0):
    return (numpy.full(int(seconds * RATE), level * 32767)).astype("<i2").tobytes()


def _sessions(**told):
    recogniser = _Recogniser(**told)
    clock = {"now": 0.0}
    sessions = StreamSessions(Transcriber(recogniser), clock=lambda: clock["now"])
    return sessions, recogniser, clock


def test_open_feed_and_finish_decode_the_whole_utterance_again():
    sessions, recogniser, _ = _sessions()

    opened = sessions.handle(_form("open", language="en"))
    fed = sessions.handle(_form("feed", pcm=_pcm(0.32, 0.5)))
    final = sessions.handle(_form("finish", pcm=_pcm(0.16)))

    assert opened == {"session": "s1", "streamer": "_Streamer", "audio_seconds": 0.0}
    assert recogniser.streamers[0].language == "en"
    assert fed == {"session": "s1", "text": "5120 samples", "speech_end": 0.32,
                   "audio_seconds": 0.32}
    assert final == {"session": "s1", "text": "Hello.", "language": "en",
                     "model": "parakeet-tdt-0.6b-v2", "audio_seconds": 0.48}
    (request,) = recogniser.requests
    assert recogniser.heard == [7680]
    assert request.language == "en" and request.initial_prompt is None
    assert recogniser.streamers[0].closed and sessions.open_count == 0


def test_the_voice_ends_where_the_last_loud_frame_ends():
    sessions, _, _ = _sessions()
    sessions.handle(_form("open"))
    sessions.handle(_form("feed", pcm=_pcm(0.5, 0.3)))

    quiet = sessions.handle(_form("feed", pcm=_pcm(1.0, 0.0001)))

    assert quiet["speech_end"] == 0.5 and quiet["audio_seconds"] == 1.5


def test_an_english_only_model_streams_english_whatever_is_asked():
    sessions, recogniser, _ = _sessions(language="en")
    sessions.handle(_form("open", language="vi"))
    assert recogniser.streamers[0].language == "en"


def test_cancel_closes_and_a_later_call_names_no_open_stream():
    sessions, recogniser, _ = _sessions()
    sessions.handle(_form("open"))

    assert sessions.handle(_form("cancel")) == {"session": "s1", "closed": True}
    assert recogniser.streamers[0].closed
    with pytest.raises(RequestError, match="no open stream"):
        sessions.handle(_form("feed", pcm=_pcm(0.1)))


def test_an_idle_session_is_closed_by_the_next_call():
    sessions, recogniser, clock = _sessions()
    sessions.handle(_form("open", session="old"))
    clock["now"] = IDLE_SECONDS + 1

    sessions.handle(_form("open", session="new"))

    assert recogniser.streamers[0].closed and sessions.open_count == 1


@pytest.mark.parametrize("form, message", [
    (_form("listen"), "op must be one of"),
    (_form("open", session=""), "names its session"),
    (_form("open", sample_rate="fast"), "whole number"),
    (_form("open", sample_rate=4000), "8000 to 96000"),
])
def test_bad_calls_are_refused(form, message):
    sessions, _, _ = _sessions()
    with pytest.raises(RequestError, match=message):
        sessions.handle(form)


def test_a_second_open_and_too_many_sessions_are_refused():
    sessions, _, _ = _sessions()
    sessions.handle(_form("open"))
    with pytest.raises(RequestError, match="already open"):
        sessions.handle(_form("open"))
    for n in range(1, MAX_SESSIONS):
        sessions.handle(_form("open", session=f"s{n + 1}"))
    with pytest.raises(RequestError, match="already holds"):
        sessions.handle(_form("open", session="one-more"))


def test_odd_pcm_and_a_sounds_model_are_refused():
    sessions, _, _ = _sessions()
    sessions.handle(_form("open"))
    with pytest.raises(RequestError, match="even number of bytes"):
        sessions.handle(_form("feed", pcm=b"\x00"))
    sounds = type("Sounds", (_Recogniser,), {"hears": "sounds"})("wav2vec2")
    with pytest.raises(RequestError, match="'wav2vec2' hears sounds, not words: it cannot "
                                           "transcribe live"):
        StreamSessions(Transcriber(sounds)).handle(_form("open"))


class _MeasuredSlower(_Recogniser):
    auto_streamer = "redecode"


@pytest.mark.parametrize("recogniser, choice, streamer", [
    (_Recogniser, "auto", "_Streamer"), (_Recogniser, "native", "_Streamer"),
    (_Recogniser, "redecode", "RedecodeStreamer"),
    (_MeasuredSlower, "auto", "RedecodeStreamer"), (_MeasuredSlower, "native", "_Streamer"),
    (FakeRecogniser, "auto", "RedecodeStreamer"), (FakeRecogniser, "native", "RedecodeStreamer")])
def test_which_decoder_a_stream_gets(recogniser, choice, streamer, capsys):
    """"auto" is what the engine's bench measured faster; "native" where there is none says so."""
    sessions = StreamSessions(Transcriber(recogniser()), choice)
    assert sessions.handle(_form("open", language="en"))["streamer"] == streamer
    assert sessions._sessions["s1"].streamer.language == "en"
    missed = choice == "native" and recogniser is FakeRecogniser
    assert ("no native streamer" in capsys.readouterr().err) is missed
