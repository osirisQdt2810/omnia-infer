"""``Phonemizer.words``: a text's words in order, each with its phonemes."""

from __future__ import annotations

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import Phonemizer, WordPhonemes


class _Letters(Phonemizer):
    inventory = "letters"

    def available(self):
        return True

    def word(self, word, language):
        return tuple(word.lower()) if word.isalpha() else ()


def test_words_keep_order_apostrophes_and_unknowns():
    assert _Letters().words("Don't serve, 42!", "en") == (
        WordPhonemes("Don't", ()), WordPhonemes("serve", tuple("serve")),
        WordPhonemes("42", ()))


def test_no_words_is_empty():
    assert _Letters().words(" ... ", "en") == ()
