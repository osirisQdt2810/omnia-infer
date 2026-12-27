"""``Transcriber`` over a recogniser that needs no engine: the request it makes of a form, and the
reply it gives."""

from __future__ import annotations

import math

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recognition, Scores
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    ReplyRequest,
    Transcriber,
)
from omnia_infer.engines.worker.server import RequestError
from tests.engines.stt.recognisers import FakeRecogniser, segment


def _form(seconds: float = 2.0, **fields: str) -> MultipartForm:
    return MultipartForm(fields={k: [v] for k, v in fields.items()},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestTranscribe:
    def test_an_english_only_model_forces_english(self):
        recogniser = FakeRecogniser("whisper-small.en")
        Transcriber(recogniser).transcribe(_form(language="fr"))
        assert recogniser.requests[0].language == "en"

    def test_a_multilingual_model_takes_the_asked_language_or_none(self):
        recogniser = FakeRecogniser()
        Transcriber(recogniser).transcribe(_form(language="vi"))
        Transcriber(recogniser).transcribe(_form())
        assert [r.language for r in recogniser.requests] == ["vi", None]

    @pytest.mark.parametrize(("seconds", "vad"), [(1.0, False), (1.5, True), (3.0, True)])
    def test_vad_is_on_from_one_and_a_half_seconds(self, seconds, vad):
        recogniser = FakeRecogniser()
        Transcriber(recogniser).transcribe(_form(seconds))
        assert recogniser.requests[0].vad is vad

    def test_the_request_carries_prompt_temperature_and_words(self):
        recogniser = FakeRecogniser()
        form = MultipartForm(fields={"prompt": ["Anki"], "temperature": ["0.4"],
                                     "timestamp_granularities[]": ["word"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        Transcriber(recogniser).transcribe(form)
        assert recogniser.requests[0] == RecognitionRequest(
            language=None, initial_prompt="Anki", word_timestamps=True, temperature=0.4,
            vad=False)

    def test_a_model_that_cannot_use_a_prompt_never_gets_one(self):
        recogniser = type("NoPrompt", (FakeRecogniser,), {"accepts_prompt": False})()
        Transcriber(recogniser).transcribe(_form(prompt="surf"))
        assert recogniser.requests[0].initial_prompt is None

    @pytest.mark.parametrize("form, said", [
        (_form(temperature="warm"), "temperature must be a number"),
        (_form(response_format="srt"), "response_format must be one of json, text, verbose_json"),
        (_form(reference_text="a" * 1001), "reference_text is longer than 1000"),
        (MultipartForm({}, {"file": b""}), "no audio file in the request"),
        (MultipartForm({}, {"file": b"junk"}), "not audio this server can decode")])
    def test_a_form_it_cannot_serve_is_refused(self, form, said):
        with pytest.raises(RequestError, match=said):
            Transcriber(FakeRecogniser()).transcribe(form)

    def test_the_reply_is_built_from_the_recogniser_s_segments(self):
        reply = Transcriber(FakeRecogniser()).transcribe(
            _form(1.0, response_format="verbose_json", word_timestamps="true"))
        assert (reply["text"], reply["language"], reply["model"], reply["duration"]) == (
            "Hello.", "en", "whisper-small", 1.0)
        assert reply["words"] == [{"word": "Hello.", "start": 0.0, "end": 1.0,
                                   "probability": 0.9}]
        assert Transcriber(FakeRecogniser()).transcribe(_form(response_format="text")) == "Hello."

    def test_a_segment_without_a_probability_gives_no_confidence(self):
        class NoProbability(FakeRecogniser):
            def recognise(self, samples, request):
                return Recognition((segment("hi"),), RecognisedInfo("en", 1.0))

        reply = Transcriber(NoProbability()).transcribe(
            _form(1.0, response_format="verbose_json"))

        assert reply["confidence"] is None
        assert (reply["segments"][0]["avg_logprob"], reply["segments"][0]["confidence"]) == (
            None, None)

    def test_the_reference_goes_to_the_reply_and_never_to_decoding(self):
        class Reference(FakeRecogniser):
            def reply(self, found, wanted):
                return wanted

        recogniser = Reference()
        wanted = Transcriber(recogniser).transcribe(_form(reference_text="serve",
                                                          word_timestamps="1"))
        assert wanted == ReplyRequest("json", True, "serve")
        assert "serve" not in repr(recogniser.requests[0])


class FakeScorer(FakeRecogniser):
    """Each candidate's probability is 1 / its length."""

    scores = True

    def score(self, samples, request):
        self.requests.append(request)
        return Scores(request.language or "fr", tuple(
            CandidateScore.of(text, [1 / len(text)] * 2) for text in request.candidates),
            {"heard": "more"})


def _score_form(seconds: float = 1.0, candidates=("Pounce.", "Pounds."), **fields: str
                ) -> MultipartForm:
    return MultipartForm(fields={"candidates": list(candidates),
                                 **{k: [v] for k, v in fields.items()}},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestScore:
    def test_each_candidate_is_scored_in_the_order_sent(self):
        scorer = FakeScorer("whisper-base")
        reply = Transcriber(scorer).score(_score_form(language="en"))

        assert reply == {
            "model": "whisper-base", "language": "en", "duration": 1.0, "heard": "more",
            "scores": [{"text": "Pounce.", "logprob": round(math.log(1 / 7), 4), "tokens": 2},
                       {"text": "Pounds.", "logprob": round(math.log(1 / 7), 4), "tokens": 2}]}
        assert scorer.requests[0].candidates == ("Pounce.", "Pounds.")

    def test_bracketed_candidates_are_read_too_and_trimmed(self):
        scorer = FakeScorer()
        form = MultipartForm(fields={"candidates[]": [" surf "], "candidates": ["stove"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        Transcriber(scorer).score(form)
        assert scorer.requests[0].candidates == ("stove", "surf")

    def test_without_a_language_the_model_detects_it_and_says_which(self):
        scorer = FakeScorer()
        reply = Transcriber(scorer).score(_score_form())
        assert (scorer.requests[0].language, reply["language"]) == (None, "fr")

    def test_an_english_only_model_scores_in_english(self):
        scorer = FakeScorer("whisper-base.en")
        Transcriber(scorer).score(_score_form(language="fr"))
        assert scorer.requests[0].language == "en"

    def test_a_model_that_cannot_score_says_so_before_anything_else(self):
        with pytest.raises(RequestError, match="'parakeet' cannot score transcripts: only a "
                                               "Whisper model or a sounds model can"):
            Transcriber(FakeRecogniser("parakeet")).score(MultipartForm({}, {}))

    @pytest.mark.parametrize(("candidates", "message"), [
        ((), "no candidate"), (("a",) * 17, "at most 16"), (("a", " "), "empty"),
        (("a" * 1001,), "longer than 1000")])
    def test_bad_candidates_are_refused(self, candidates, message):
        with pytest.raises(RequestError, match=message):
            Transcriber(FakeScorer()).score(_score_form(candidates=candidates))

    def test_a_clip_over_one_window_is_refused(self):
        with pytest.raises(RequestError, match="at most 30 s"):
            Transcriber(FakeScorer()).score(_score_form(30.5))

    def test_an_empty_file_is_refused(self):
        form = MultipartForm(fields={"candidates": ["a"]}, files={"file": b""})
        with pytest.raises(RequestError, match="no audio"):
            Transcriber(FakeScorer()).score(form)


class TestCandidateScore:
    def test_the_mean_log_probability_over_the_tokens(self):
        score = CandidateScore.of("Pounce.", [0.5, 0.25])
        assert (score.logprob, score.tokens) == (round((math.log(0.5) + math.log(0.25)) / 2, 4),
                                                 2)
        assert score.row() == {"text": "Pounce.", "logprob": score.logprob, "tokens": 2}

    def test_a_zero_probability_is_floored_not_infinite(self):
        assert CandidateScore.of("x", [0.0]).logprob == round(math.log(1e-10), 4)
