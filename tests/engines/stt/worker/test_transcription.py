"""``SpeechWorker`` over an injected recogniser: the request it builds and the reply it gives."""

from __future__ import annotations

import math

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
)
from omnia_infer.engines.stt.worker.transcription import (
    SAMPLE_RATE,
    CandidateScore,
    RecognitionRequest,
    RequestError,
    SpeechWorker,
)


class _FakeRecogniser:
    """Decodes ``audio`` to ``len(audio)`` samples and records each request."""

    output = "text"
    accepts_prompt = True
    word_timestamps = True
    inventory = ""

    def __init__(self, *, undecodable: bool = False) -> None:
        self.loaded = False
        self.requests: list[RecognitionRequest] = []
        self.undecodable = undecodable

    def load(self) -> None:
        self.loaded = True

    def describe(self) -> str:
        return "fake"

    def decode(self, audio: bytes) -> list[float]:
        if self.undecodable:
            raise RequestError("the file is not audio this server can decode: junk")
        return [0.0] * len(audio)

    def recognise(self, samples, request):
        self.requests.append(request)
        segment = RecognisedSegment(id=0, seek=0, start=0.0, end=1.0, text=" Hello.",
                                    tokens=(1, 2), temperature=0.0, avg_logprob=-0.1,
                                    compression_ratio=1.0, no_speech_prob=0.0,
                                    words=(RecognisedWord(" Hello.", 0.0, 1.0, 0.9),))
        return Recognition((segment,), RecognisedInfo("en", len(samples) / SAMPLE_RATE))


def _form(seconds: float = 2.0, **fields: str) -> MultipartForm:
    return MultipartForm(fields={k: [v] for k, v in fields.items()},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestSpeechWorker:
    def test_loaded_follows_the_recogniser(self):
        worker = SpeechWorker("whisper-small", _FakeRecogniser())
        assert not worker.loaded
        worker.load()
        assert worker.loaded

    def test_an_english_only_model_forces_english(self):
        recogniser = _FakeRecogniser()
        SpeechWorker("whisper-small.en", recogniser).transcribe(_form(language="fr"))
        assert recogniser.requests[0].language == "en"

    def test_a_multilingual_model_takes_the_asked_language_or_none(self):
        recogniser = _FakeRecogniser()
        worker = SpeechWorker("whisper-small", recogniser)
        worker.transcribe(_form(language="vi"))
        worker.transcribe(_form())
        assert [r.language for r in recogniser.requests] == ["vi", None]

    @pytest.mark.parametrize(("seconds", "vad"), [(1.0, False), (1.5, True), (3.0, True)])
    def test_vad_is_on_from_one_and_a_half_seconds(self, seconds, vad):
        recogniser = _FakeRecogniser()
        SpeechWorker("whisper-small", recogniser).transcribe(_form(seconds))
        assert recogniser.requests[0].vad is vad

    def test_the_request_carries_prompt_temperature_and_words(self):
        recogniser = _FakeRecogniser()
        form = MultipartForm(fields={"prompt": ["Anki"], "temperature": ["0.4"],
                                     "timestamp_granularities[]": ["word"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        SpeechWorker("whisper-small", recogniser).transcribe(form)
        assert recogniser.requests[0] == RecognitionRequest(
            language=None, initial_prompt="Anki", word_timestamps=True, temperature=0.4,
            vad=False)

    def test_a_bad_temperature_is_refused(self):
        with pytest.raises(RequestError, match="temperature"):
            SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(
                _form(temperature="warm"))

    def test_an_empty_file_is_refused(self):
        form = MultipartForm(fields={}, files={"file": b""})
        with pytest.raises(RequestError, match="no audio"):
            SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(form)

    def test_undecodable_audio_is_refused(self):
        with pytest.raises(RequestError, match="decode"):
            SpeechWorker("whisper-small", _FakeRecogniser(undecodable=True)).transcribe(
                _form())

    def test_the_reply_is_built_from_the_recogniser_s_segments(self):
        fmt, reply = SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(
            _form(1.0, response_format="verbose_json", word_timestamps="true"))
        assert fmt == "verbose_json"
        assert (reply["text"], reply["language"], reply["model"], reply["duration"]) == (
            "Hello.", "en", "whisper-small", 1.0)
        assert reply["words"] == [{"word": "Hello.", "start": 0.0, "end": 1.0,
                                   "probability": 0.9}]

    def test_a_segment_without_a_probability_gives_no_confidence(self):
        class _NoProbability(_FakeRecogniser):
            def recognise(self, samples, request):
                segment = RecognisedSegment(id=0, seek=0, start=0.0, end=1.0, text="hi",
                                            tokens=(), temperature=0.0, avg_logprob=None,
                                            compression_ratio=0.0, no_speech_prob=0.0)
                return Recognition((segment,), RecognisedInfo("en", 1.0))

        _fmt, reply = SpeechWorker("parakeet-tdt-0.6b-v2", _NoProbability()).transcribe(
            _form(1.0, response_format="verbose_json"))

        assert reply["confidence"] is None
        assert (reply["segments"][0]["avg_logprob"], reply["segments"][0]["confidence"]) == (
            None, None)


class _NoPrompt(_FakeRecogniser):
    accepts_prompt = False


class _FakePhonemes(_FakeRecogniser):
    """A phoneme recogniser: hears /s t oʊ v/ and records each request."""

    output = "phonemes"
    accepts_prompt = False
    word_timestamps = False
    inventory = "espeak-ipa"

    def recognise(self, samples, request):
        from omnia_infer.engines.stt.worker.base import RecognisedPhoneme

        self.requests.append(request)
        heard = tuple(RecognisedPhoneme(s, i * 0.1, i * 0.1 + 0.08, 0.9)
                      for i, s in enumerate(["s", "t", "oʊ", "v"]))
        segment = RecognisedSegment(id=0, seek=0, start=0.0, end=0.4, text="s t oʊ v",
                                    tokens=(), temperature=0.0, avg_logprob=-0.1,
                                    compression_ratio=0.0, no_speech_prob=0.0)
        return Recognition((segment,), RecognisedInfo("en", 0.5), heard)


class _FakeG2p:
    inventory = "cmudict-ipa"

    def __init__(self):
        self.calls = []

    def words(self, text, language):
        from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import WordPhonemes

        self.calls.append((text, language))
        return tuple(WordPhonemes(w, ("s", "ˈɜː", "v") if w == "serve" else ())
                     for w in text.split())


class TestPrompts:
    def test_a_backend_that_cannot_use_a_prompt_never_gets_one(self):
        recogniser = _NoPrompt()
        SpeechWorker("moonshine-base", recogniser).transcribe(_form(prompt="surf"))
        assert recogniser.requests[0].initial_prompt is None

    def test_a_forced_language_wins_over_the_request_s(self):
        recogniser = _FakeRecogniser()
        worker = SpeechWorker("distil-whisper-large-v3", recogniser, language="en")
        worker.transcribe(_form(language="fr"))
        assert recogniser.requests[0].language == "en" and worker.english_only


class TestPhonemeReplies:
    def test_verbose_json_carries_the_heard_phonemes_and_the_reference(self):
        g2p = _FakeG2p()
        _fmt, reply = SpeechWorker("wav2vec2-phonemes-large", _FakePhonemes(), g2p).transcribe(
            _form(1.0, response_format="verbose_json", reference_text="serve Anki",
                  language="en", timestamp_granularities="word"))

        assert reply["text"] == "s t oʊ v"
        assert reply["phoneme_inventory"] == "espeak-ipa"
        assert reply["reference_inventory"] == "cmudict-ipa"
        assert reply["reference_phonemes"] == [
            {"word": "serve", "phonemes": ["s", "ˈɜː", "v"]}, {"word": "Anki", "phonemes": []}]
        assert reply["phonemes"][2] == {"phoneme": "oʊ", "start": 0.2, "end": 0.28,
                                        "probability": 0.9}
        assert "words" not in reply
        assert g2p.calls == [("serve Anki", "en")]

    def test_json_has_no_timed_phonemes_and_no_reference_without_a_text(self):
        _fmt, reply = SpeechWorker("wav2vec2-phonemes-large", _FakePhonemes(),
                                   _FakeG2p()).transcribe(_form(1.0))
        assert reply["phoneme_inventory"] == "espeak-ipa"
        assert "phonemes" not in reply and "reference_phonemes" not in reply

    def test_text_is_the_heard_ipa(self):
        fmt, reply = SpeechWorker("wav2vec2-phonemes-large", _FakePhonemes(),
                                  _FakeG2p()).transcribe(
            _form(1.0, response_format="text", reference_text="serve"))
        assert (fmt, reply) == ("text", "s t oʊ v")

    def test_the_reference_never_reaches_decoding(self):
        recogniser = _FakePhonemes()
        SpeechWorker("wav2vec2-phonemes-large", recogniser, _FakeG2p()).transcribe(
            _form(1.0, reference_text="serve", prompt="serve"))
        (request,) = recogniser.requests
        assert request.initial_prompt is None
        assert "serve" not in repr(request)

    def test_a_word_model_ignores_a_reference(self):
        _fmt, reply = SpeechWorker("whisper-small", _FakeRecogniser(), _FakeG2p()).transcribe(
            _form(1.0, response_format="verbose_json", reference_text="serve"))
        assert not {"phoneme_inventory", "reference_phonemes", "phonemes"} & set(reply)

    def test_a_reference_over_1000_characters_is_refused(self):
        with pytest.raises(RequestError, match="reference_text"):
            SpeechWorker("wav2vec2-phonemes-large", _FakePhonemes()).transcribe(
                _form(1.0, reference_text="a" * 1001))


class _FakeScorer(_FakeRecogniser):
    """A recogniser that scores: each candidate's probability is 1 / its length."""

    scores = True

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scored: list = []

    def score(self, samples, request):
        from omnia_infer.engines.stt.worker.transcription import CandidateScore

        self.scored.append(request)
        return request.language or "fr", tuple(
            CandidateScore.of(text, [1 / len(text)] * 2) for text in request.candidates)


def _score_form(seconds: float = 1.0, candidates=("Pounce.", "Pounds."), **fields: str
                ) -> MultipartForm:
    return MultipartForm(fields={"candidates": list(candidates),
                                 **{k: [v] for k, v in fields.items()}},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestScore:
    def test_each_candidate_is_scored_in_the_order_sent(self):
        scorer = _FakeScorer()
        reply = SpeechWorker("whisper-base", scorer).score(_score_form(language="en"))

        assert reply == {"model": "whisper-base", "language": "en", "duration": 1.0, "scores": [
            {"text": "Pounce.", "logprob": round(math.log(1 / 7), 4), "tokens": 2},
            {"text": "Pounds.", "logprob": round(math.log(1 / 7), 4), "tokens": 2}]}
        assert scorer.scored[0].candidates == ("Pounce.", "Pounds.")

    def test_bracketed_candidates_are_read_too_and_trimmed(self):
        scorer = _FakeScorer()
        form = MultipartForm(fields={"candidates[]": [" surf "], "candidates": ["stove"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        SpeechWorker("whisper-base", scorer).score(form)
        assert scorer.scored[0].candidates == ("stove", "surf")

    def test_without_a_language_the_model_detects_it_and_says_which(self):
        scorer = _FakeScorer()
        reply = SpeechWorker("whisper-base", scorer).score(_score_form())
        assert (scorer.scored[0].language, reply["language"]) == (None, "fr")

    def test_an_english_only_model_scores_in_english(self):
        scorer = _FakeScorer()
        SpeechWorker("whisper-base.en", scorer).score(_score_form(language="fr"))
        assert scorer.scored[0].language == "en"

    def test_a_model_that_cannot_score_is_refused(self):
        with pytest.raises(RequestError, match="cannot score"):
            SpeechWorker("parakeet-tdt-0.6b-v2", _FakeRecogniser()).score(_score_form())

    @pytest.mark.parametrize(("candidates", "message"), [
        ((), "no candidate"), (("a",) * 17, "at most 16"), (("a", " "), "empty"),
        (("a" * 1001,), "longer than 1000")])
    def test_bad_candidates_are_refused(self, candidates, message):
        with pytest.raises(RequestError, match=message):
            SpeechWorker("whisper-base", _FakeScorer()).score(
                _score_form(candidates=candidates))

    def test_a_clip_over_one_window_is_refused(self):
        with pytest.raises(RequestError, match="at most 30 s"):
            SpeechWorker("whisper-base", _FakeScorer()).score(_score_form(30.5))

    def test_an_empty_file_is_refused(self):
        form = MultipartForm(fields={"candidates": ["a"]}, files={"file": b""})
        with pytest.raises(RequestError, match="no audio"):
            SpeechWorker("whisper-base", _FakeScorer()).score(form)


class _FakeSoundScorer(_FakePhonemes):
    """A phoneme recogniser that scores: each candidate's mean is minus its phoneme count."""

    scores = True

    def __init__(self) -> None:
        super().__init__()
        self.scored: list = []

    def score_sounds(self, samples, request):
        from omnia_infer.engines.stt.worker.base import RecognisedPhoneme, SoundScores

        self.scored.append(request)
        heard = (RecognisedPhoneme("s", 0.0, 0.1, 0.9), RecognisedPhoneme("ɜː", 0.1, 0.2, 0.8))
        return SoundScores(heard, tuple(
            CandidateScore(text, -float(len(sounds)), len(sounds), sounds) if sounds
            else CandidateScore.unscored(text)
            for text, sounds in zip(request.candidates, request.phonemes, strict=True)))


class TestSoundScores:
    def test_candidates_are_scored_by_their_g2p_phonemes_with_what_was_heard(self):
        scorer, g2p = _FakeSoundScorer(), _FakeG2p()
        reply = SpeechWorker("wav2vec2-phonemes-large", scorer, g2p).score(
            _score_form(candidates=("serve", "serve Anki")))

        (request,) = scorer.scored
        assert request.phonemes == (("s", "ˈɜː", "v"), ())  # "Anki": a word it does not know
        assert request.language == "en"  # a phoneme model's G2P reads English by default
        assert reply == {
            "model": "wav2vec2-phonemes-large", "language": "en", "duration": 1.0,
            "phoneme_inventory": "espeak-ipa", "heard": "s ɜː", "scores": [
                {"text": "serve", "logprob": -3.0, "tokens": 3, "phonemes": ["s", "ˈɜː", "v"]},
                {"text": "serve Anki", "logprob": round(math.log(1e-10), 4), "tokens": 0,
                 "phonemes": []}]}
        assert g2p.calls == [("serve", "en"), ("serve Anki", "en")]

    def test_a_phoneme_model_without_a_g2p_cannot_score(self):
        with pytest.raises(RequestError, match="no G2P"):
            SpeechWorker("wav2vec2-phonemes-large", _FakeSoundScorer()).score(_score_form())

    def test_a_phoneme_model_that_does_not_score_is_refused(self):
        with pytest.raises(RequestError, match="Whisper model or a sounds model"):
            SpeechWorker("wav2vec2-phonemes-large", _FakePhonemes(), _FakeG2p()).score(
                _score_form())


class TestCandidateScore:
    def test_the_mean_log_probability_over_the_tokens(self):
        score = CandidateScore.of("Pounce.", [0.5, 0.25])
        assert (score.logprob, score.tokens) == (round((math.log(0.5) + math.log(0.25)) / 2, 4),
                                                 2)

    def test_a_word_model_s_row_has_no_phonemes_key(self):
        assert "phonemes" not in CandidateScore.of("x", [0.5]).row()
        assert CandidateScore("x", -1.0, 1, ("s",)).row()["phonemes"] == ["s"]

    def test_a_zero_probability_is_floored_not_infinite(self):
        assert CandidateScore.of("x", [0.0]).logprob == round(math.log(1e-10), 4)
