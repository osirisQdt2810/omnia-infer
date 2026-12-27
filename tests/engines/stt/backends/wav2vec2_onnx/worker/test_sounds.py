"""``ReferenceSounds`` and ``SoundScore``: what a reply says of sounds, over a G2P that knows one
word."""

from __future__ import annotations

import math

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import (
    Phonemizer,
    WordPhonemes,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.sounds import (
    HeardPhoneme,
    ReferenceSounds,
    SoundRecognition,
    SoundScore,
)
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo
from omnia_infer.engines.stt.worker.transcription import ReplyRequest


class OneWord(Phonemizer):
    inventory = "cmudict-ipa"

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def available(self) -> bool:
        return True

    def word(self, word: str, language: str) -> tuple[str, ...]:
        return ("s", "ˈɜː", "v") if word == "serve" else ()

    def words(self, text: str, language: str) -> tuple[WordPhonemes, ...]:
        self.asked.append((text, language))
        return super().words(text, language)


HEARD = SoundRecognition((), RecognisedInfo("", 0.5), tuple(
    HeardPhoneme(s, i * 0.1, i * 0.1 + 0.08, 0.9) for i, s in enumerate(["s", "t", "oʊ", "v"])))


def test_verbose_json_carries_the_heard_phonemes_and_the_reference():
    g2p = OneWord()
    fields = ReferenceSounds(g2p, "espeak-ipa").fields(
        HEARD, ReplyRequest("verbose_json", reference_text="serve Anki"))

    assert (fields["phoneme_inventory"], fields["reference_inventory"]) == ("espeak-ipa",
                                                                            "cmudict-ipa")
    assert fields["reference_phonemes"] == [
        {"word": "serve", "phonemes": ["s", "ˈɜː", "v"]}, {"word": "Anki", "phonemes": []}]
    assert fields["phonemes"][2] == {"phoneme": "oʊ", "start": 0.2, "end": 0.28,
                                     "probability": 0.9}
    assert g2p.asked == [("serve Anki", "en")]  # English, unless the request says otherwise


def test_json_has_no_timed_phonemes_and_no_reference_without_a_text():
    reference = ReferenceSounds(OneWord(), "cmudict-ipa")
    assert reference.fields(HEARD, ReplyRequest("json", reference_text=" ")) == {
        "phoneme_inventory": "cmudict-ipa"}
    assert "reference_inventory" not in reference.fields(
        HEARD, ReplyRequest("json", reference_text="serve"))  # one alphabet for both


def test_a_candidate_with_a_word_it_does_not_know_has_no_sounds():
    reference = ReferenceSounds(OneWord(), "espeak-ipa")
    assert reference.of_candidate("serve serve", "en") == ("s", "ˈɜː", "v") * 2
    assert reference.of_candidate("serve Anki", "en") == ()
    assert reference.of_candidate("?!", "en") == ()


def test_a_score_lists_its_phonemes_and_one_without_any_is_at_the_floor():
    assert SoundScore("serve", -0.5, 3, ("s", "ɜː", "v")).row() == {
        "text": "serve", "logprob": -0.5, "tokens": 3, "phonemes": ["s", "ɜː", "v"]}
    assert SoundScore.unscored("Anki").row() == {
        "text": "Anki", "logprob": round(math.log(1e-10), 4), "tokens": 0, "phonemes": []}
