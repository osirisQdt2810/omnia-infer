"""``FasterWhisperRecogniser``: the request as faster-whisper's keywords, against a fake model."""

from __future__ import annotations

import argparse

from omnia_infer.workers.stt import FasterWhisperRecogniser, Recognition, RecognitionRequest


class TestFasterWhisperRecogniser:
    def test_the_request_maps_onto_faster_whisper_s_keywords(self):
        calls = []

        class _Model:
            def transcribe(self, samples, **options):
                calls.append(options)
                return iter(["segment"]), "info"

        recogniser = FasterWhisperRecogniser("/models/x", beam_size=3)
        recogniser._model = _Model()
        recognition = recogniser.recognise([0.0], RecognitionRequest(
            language="en", initial_prompt=None, word_timestamps=True, temperature=None,
            vad=True))

        assert recognition == Recognition(("segment",), "info")
        assert calls == [{"beam_size": 3, "word_timestamps": True, "language": "en",
                          "initial_prompt": None, "vad_filter": True}]
        assert recogniser.describe() == "cpu (int8)"

    def test_it_is_built_from_the_command_line(self):
        namespace = argparse.Namespace(model_dir="/m", device="cuda", compute_type="float16",
                                       cpu_threads=4, beam_size=2, dll_dir=["/cuda"],
                                       additional_config='{"stt.faster_whisper": {}}')

        recogniser = FasterWhisperRecogniser.from_args(namespace)

        assert (recogniser.model_dir, recogniser.device, recogniser.compute_type,
                recogniser.cpu_threads, recogniser.beam_size, recogniser.dll_dirs,
                dict(recogniser.tables)) == (
            "/m", "cuda", "float16", 4, 2, ("/cuda",), {"stt.faster_whisper": {}})
        assert FasterWhisperRecogniser.name == "faster_whisper"
