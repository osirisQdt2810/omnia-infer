"""``CmudictPhonemizer``: ARPAbet to IPA, the first pronunciation, unknown words, English only."""

from __future__ import annotations

import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import CmudictPhonemizer
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.cmudict import ARPABET_IPA

#: Every phone in the CMU dictionary's own phone set (cmudict.phones).
CMU_PHONES = {"AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F",
              "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S",
              "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH"}


@pytest.fixture
def dictionary(tmp_path):
    path = tmp_path / "cmudict.dict"
    path.write_text("surf S ER1 F\nserve S ER1 V\nserve(2) S ER0 V\nabout AH0 B AW1 T # note\n"
                    "father F AA1 DH ER0\n\nmcdonald's M AH0 K D AA1 N AH0 L D Z\ndoh D OW1\n"
                    "what W AH1 T\nhe HH IY1\nhell HH EH1 L\nmcdonald M AH0 K D AA1 N AH0 L D\n",
                    encoding="utf-8")
    return path


def test_every_cmu_phone_has_an_ipa_symbol():
    assert set(ARPABET_IPA) == CMU_PHONES


def test_words_become_ipa_with_stress_and_reduced_vowels(dictionary):
    g2p = CmudictPhonemizer(dictionary)
    assert g2p.available() and g2p.inventory == "cmudict-ipa"
    assert g2p.word("Surf", "en") == ("s", "ˈɜː", "f")
    assert g2p.word("serve", "en-US") == ("s", "ˈɜː", "v")  # the first pronunciation
    assert g2p.word("about", "en") == ("ə", "b", "ˈaʊ", "t")
    assert g2p.word("father", "en") == ("f", "ˈɑː", "ð", "ɚ")
    assert g2p.word("McDonald’s", "en")[-1] == "z"


def test_an_unknown_word_or_another_language_has_no_phonemes(dictionary):
    g2p = CmudictPhonemizer(dictionary)
    assert g2p.word("Anki", "en") == ()
    assert g2p.word("surf", "vi") == ()


def test_a_missing_file_knows_no_word(tmp_path):
    g2p = CmudictPhonemizer(tmp_path / "none.dict")
    assert not g2p.available()
    assert g2p.word("surf", "en") == ()


def test_secondary_stress_and_an_unknown_phone():
    assert CmudictPhonemizer.ipa(["EY2", "QQ"]) == ("ˌeɪ", "qq")


def test_a_word_listed_without_its_apostrophe_is_still_read(dictionary):
    # "D'oh." heard by a speech model: the dictionary has "doh"; unknown, it scored the floor
    # and made any other candidate look 10^8 times likelier.
    g2p = CmudictPhonemizer(dictionary)
    assert g2p.word("D'oh", "en") == ("d", "ˈoʊ")
    assert g2p.word("what's", "en") == ("w", "ˈʌ", "t")
    assert g2p.word("mcdonald's", "en")[-1] == "z"  # listed as it is: not "mcdonald"
    assert g2p.word("he'll", "en") == g2p.word("he", "en")  # never "hell"
    assert g2p.word("zzz'q", "en") == ()
