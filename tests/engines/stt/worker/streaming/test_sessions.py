"""``StreamSessions``: a live transcription's calls (1.5, D50): open, feed (the text so far, the
audio received, where the voice was last heard) and finish (the whole utterance decoded again).
(What a session is, and what is refused: ``tests/engines/worker/test_live_sessions.py``.)"""

from __future__ import annotations

import numpy
import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE as RATE
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.streaming.sessions import MAX_SECONDS, StreamSessions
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
    return StreamSessions(Transcriber(recogniser)), recogniser


def test_open_feed_and_finish_decode_the_whole_utterance_again():
    sessions, recogniser = _sessions()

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
    sessions, _ = _sessions()
    sessions.handle(_form("open"))
    sessions.handle(_form("feed", pcm=_pcm(0.5, 0.3)))

    quiet = sessions.handle(_form("feed", pcm=_pcm(1.0, 0.0001)))

    assert quiet["speech_end"] == 0.5 and quiet["audio_seconds"] == 1.5


def test_an_english_only_model_streams_english_whatever_is_asked():
    sessions, recogniser = _sessions(language="en")
    sessions.handle(_form("open", language="vi"))
    assert recogniser.streamers[0].language == "en"


def test_cancel_closes_and_a_later_call_names_no_open_stream():
    sessions, recogniser = _sessions()
    sessions.handle(_form("open"))

    assert sessions.handle(_form("cancel")) == {"session": "s1", "closed": True}
    assert recogniser.streamers[0].closed
    with pytest.raises(RequestError, match="no open stream"):
        sessions.handle(_form("feed", pcm=_pcm(0.1)))


def test_it_holds_so_many_streams_and_no_more():
    sessions, _ = _sessions()
    for n in range(sessions.max_open):
        sessions.handle(_form("open", session=f"s{n}"))
    with pytest.raises(RequestError, match="this model already holds 8 live transcriptions"):
        sessions.handle(_form("open", session="one-more"))


def test_an_utterance_past_the_limit_is_refused_and_can_still_be_finished():
    sessions, _ = _sessions()
    sessions.handle(_form("open"))
    sessions.handle(_form("feed", pcm=_pcm(MAX_SECONDS)))
    with pytest.raises(RequestError, match="takes at most 120 s of audio"):
        sessions.handle(_form("feed", pcm=_pcm(0.1)))
    assert sessions.handle(_form("finish"))["audio_seconds"] == MAX_SECONDS


def test_a_model_of_sounds_is_refused():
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
    assert sessions._open["s1"].streamer.language == "en"
    missed = choice == "native" and recogniser is FakeRecogniser
    assert ("no native streamer" in capsys.readouterr().err) is missed
