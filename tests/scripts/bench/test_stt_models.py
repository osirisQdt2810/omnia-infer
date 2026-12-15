"""``scripts/bench/stt_models.py``: the scorers, the fit verdicts, the clip file, a folder of
recordings, and one bench run against a fake gateway (no model, no audio device)."""

from __future__ import annotations

import io
import json
import wave

import pytest

from scripts.bench import stt_models as bench


def _wav(seconds: float = 1.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\0\0" * int(16000 * seconds))
    return buffer.getvalue()


class TestScorer:
    def test_words_are_lowercased_without_punctuation(self):
        assert bench.Scorer.words("Serve the SOUP, it’s hot!") == [
            "serve", "the", "soup", "it's", "hot"]

    @pytest.mark.parametrize("reference, heard, rate", [
        ("serve the soup", "serve the soup", 0.0),
        ("serve the soup", "serve soup", 0.3333),
        ("surf", "stove", 1.0),
        ("", "", 0.0),
        ("", "noise", 1.0),
    ])
    def test_the_word_error_rate(self, reference, heard, rate):
        assert bench.Scorer.wer(reference, heard) == rate

    def test_an_exact_word(self):
        assert bench.Scorer.exact("surf", "Surf.")
        assert not bench.Scorer.exact("surf", "Serve.")

    def test_the_phoneme_error_rate_ignores_stress_and_tie_bars(self):
        reference = [["s", "ˈɜː", "v"]]
        assert bench.Scorer.per(reference, ["s", "ɜː", "v"]) == 0.0
        assert bench.Scorer.per(reference, ["s", "t", "oʊ", "v"]) == pytest.approx(0.6667)
        assert bench.Scorer.phones(["t͡ʃ", "ˌeɪ", "ˈ"]) == ["tʃ", "eɪ"]


class TestFitVerdict:
    @pytest.mark.parametrize("peak, needs, status, suggested", [
        (1000.0, 1300, "ok", 1200),
        (1200.0, 1300, "warn", 1400),
        (1400.0, 1300, "fail", 1700),
    ])
    def test_the_rule(self, peak, needs, status, suggested):
        verdict = bench.FitVerdict("m", "cpu", peak, needs)
        assert (verdict.status, verdict.suggested_mib) == (status, suggested)


def test_the_clip_file_names_words_sentences_long_takes_and_mismatches():
    clips = bench.ClipSet.load()
    assert {"surf", "serve", "stove"} <= set(clips.words)
    assert len(clips.sentences) >= 5 and set(clips.long) == {"30s", "90s"}
    assert ("stove", "serve") in clips.mismatches
    texts = clips.texts(["A", "B"])
    assert ("A:surf", "word", "surf", "surf", "A") in texts
    assert ("B:stove>serve", "mismatch", "stove", "serve", "B") in texts
    assert [t[0] for t in texts if t[1] == "long"] == ["A:30s", "A:90s"]


def test_recordings_come_with_their_labels_and_an_unlabelled_take_is_not_scored(tmp_path):
    (tmp_path / "a.wav").write_bytes(_wav())
    (tmp_path / "b.wav").write_bytes(_wav())
    (tmp_path / "labels.toml").write_text(
        '[[take]]\nfile = "a.wav"\nexpected = "surf"\n\n[[take]]\nfile = "b.wav"\n'
        'expected = ""\n', encoding="utf-8")

    labelled, unlabelled = bench.RecordingSet.clips(tmp_path)

    assert (labelled.id, labelled.kind, labelled.expected) == ("rec:a.wav", "recording", "surf")
    gateway = _FakeGateway()
    (result,) = bench.SttBench(gateway, [unlabelled], runs=1, prompt_variants=True,
                               log=lambda line: None).run(
        [("whisper-small.en", "gpu", 1800, ("prompt",))])
    assert all(row.exact is None and row.error is None for row in result.rows)
    assert all("prompt" not in fields for _, _, fields in gateway.forms)


class _FakeGateway:
    """Answers each model as configured, and records every form it was sent."""

    def __init__(self):
        self.forms: list[tuple[str, str, dict]] = []
        self.stops = 0

    def stop_all(self):
        self.stops += 1

    def transcribe(self, model, mode, audio, fields):
        self.forms.append((model, mode, dict(fields)))
        if model == "phonemes":
            return {"text": "s t oʊ v", "reference_phonemes": [
                {"word": fields["reference_text"], "phonemes": ["s", "ˈɜː", "v"]}]}, 0.2
        heard = "surf" if fields.get("prompt") else "Stove."
        return {"text": heard, "confidence": 0.5}, 0.1


def test_a_run_scores_each_variant_and_tries_a_prompt_where_it_may():
    gateway = _FakeGateway()
    clips = [bench.Clip("A:surf", "word", "surf", "surf", _wav(0.5)),
             bench.Clip("A:s0", "sentence", "serve it", "serve it", _wav(2.0))]
    results = bench.SttBench(gateway, clips, runs=2, prompt_variants=True,
                             peak=lambda model: 900.0, log=lambda line: None).run([
        ("whisper-small.en", "gpu", 1800, ("prompt", "word_timestamps")),
        ("moonshine-base", "cpu", 600, ()),
        ("phonemes", "cpu", 1300, ("phonemes",))])

    whisper, moonshine, phonemes = results
    assert whisper.load_s == 0.1 and whisper.peak_mib == 900.0
    assert whisper.summary()["word_exact"] == 0.0
    assert whisper.summary(prompt=True)["word_exact"] == 1.0
    assert not any(r.prompt for r in moonshine.rows)
    assert all("prompt" not in f for m, _, f in gateway.forms if m != "whisper-small.en")
    assert {f.get("reference_text") for m, _, f in gateway.forms if m == "phonemes"} == {
        "surf", "serve it"}
    assert phonemes.summary()["per"] == pytest.approx(0.6667)
    assert moonshine.fit().status == "fail" and phonemes.fit().status == "ok"
    assert gateway.stops == 4


def test_the_report_renders_and_round_trips_through_json():
    result = bench.VariantResult("moonshine-base", "cpu", 600, (), load_s=1.2, peak_mib=420.0)
    result.rows.append(bench.Row("moonshine-base", "cpu", "A:surf", "word", False, "surf",
                                 "Surf", None, 0.05, 0.5, exact=True))
    report = bench.Report([result])

    again = bench.Report.from_json(json.loads(json.dumps(report.to_json())))

    assert again.table() == report.table()
    assert "| moonshine-base | cpu | 100% |" in report.table()
    assert report.fits()[0].status == "ok"
