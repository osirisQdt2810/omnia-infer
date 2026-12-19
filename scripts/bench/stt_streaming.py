#!/usr/bin/env python3
"""Measure live transcription through a gateway (1.5, D50): ``WebSocket /v1/audio/stream``.

    python -m scripts.bench.stt_streaming --url http://127.0.0.1:8771 --key <token> \\
        --model parakeet-tdt-0.6b-v2 --mode gpu --out stream-bench.json

Each sentence of ``stt_clips.toml`` (or ``--text``, one per flag), spoken by macOS's ``say``
(or ``--wav FILE``, with ``--expect`` its words), is streamed at the speed it was spoken (20 ms
chunks; ``--fast`` sends it as quickly as the socket takes it), then a second of silence (the
pause the endpoint listens for) and ``finish``. Per clip: seconds to ``ready``; the first
partial's delay after the first audio; each partial's lag behind the audio it covers; when the
``endpoint`` came after the speech ended; the ``final``'s delay after ``finish``; and the final's
word error rate against the text. ``--language`` asks for a language (a model that cannot
stream it answers ``language_unsupported``, which is reported).
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import statistics
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omnia_infer.client import InferClient, InferError  # noqa: E402
from omnia_infer.client.schemas.openai.transcription import (  # noqa: E402
    StreamEventType,
    StreamStart,
)
from scripts.bench.stt_models import ClipSet, SayVoices, Scorer  # noqa: E402

#: The chunk the audio is sent in (seconds), as a microphone delivers it.
CHUNK_SECONDS = 0.02
#: The silence sent after the speech: the pause an endpoint listens for (seconds).
TAIL_SECONDS = 1.6


@dataclasses.dataclass
class StreamResult:
    """One clip streamed: what came back, and when (seconds)."""

    text: str
    expected: str
    speech_seconds: float
    ready: float = 0.0
    first_partial: Optional[float] = None
    lags: list = dataclasses.field(default_factory=list)
    endpoint_after_speech: Optional[float] = None
    final_after_finish: Optional[float] = None
    final: str = ""
    partials: int = 0
    error: str = ""

    @property
    def wer(self) -> Optional[float]:
        return None if self.error else Scorer.wer(self.expected, self.final)

    def row(self) -> dict[str, Any]:
        lags = sorted(self.lags)
        return {"text": self.text, "final": self.final, "error": self.error,
                "speech_s": round(self.speech_seconds, 2), "ready_s": round(self.ready, 3),
                "first_partial_s": _round(self.first_partial),
                "partial_lag_p50_s": _round(statistics.median(lags)) if lags else None,
                "partial_lag_max_s": _round(lags[-1]) if lags else None,
                "partials": self.partials,
                "endpoint_after_speech_s": _round(self.endpoint_after_speech),
                "final_after_finish_s": _round(self.final_after_finish),
                "wer": _round(self.wer)}


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 3)


class StreamBench:
    """Streams clips to one model through one gateway."""

    def __init__(self, client: InferClient, model: str, *, language: str = "",
                 fast: bool = False) -> None:
        self.client = client
        self.model = model
        self.language = language
        self.fast = fast

    def run(self, wav: bytes, text: str, expected: str) -> StreamResult:
        with wave.open(io.BytesIO(wav)) as clip:
            rate, width, channels = clip.getframerate(), clip.getsampwidth(), clip.getnchannels()
            pcm = clip.readframes(clip.getnframes())
        if width != 2 or channels != 1:
            raise SystemExit("the bench streams 16-bit mono WAV")
        result = StreamResult(text, expected, len(pcm) / 2 / rate)
        began = time.perf_counter()
        try:
            stream = self.client.stream_transcription(StreamStart(
                model=self.model, language=self.language, sample_rate=rate))
        except (InferError, OSError) as exc:
            result.error = str(exc)
            return result
        sent = {"seconds": 0.0, "first": None, "finish": None}
        reader = threading.Thread(target=self._read, args=(stream, result, sent, began),
                                  daemon=True)
        reader.start()
        chunk = int(rate * CHUNK_SECONDS) * 2
        audio = pcm + bytes(int(rate * TAIL_SECONDS) * 2)
        start = time.perf_counter()
        try:
            for offset in range(0, len(audio), chunk):
                if not self.fast:
                    wait = start + offset / 2 / rate - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                stream.send_audio(audio[offset:offset + chunk])
                if sent["first"] is None:
                    sent["first"] = time.perf_counter()
                sent["seconds"] = (offset + chunk) / 2 / rate
            sent["finish"] = time.perf_counter()
            stream.finish()
        except OSError as exc:
            result.error = result.error or str(exc)
        reader.join(timeout=60)
        stream.close()
        return result

    @staticmethod
    def _read(stream: Any, result: StreamResult, sent: dict, began: float) -> None:
        try:
            for event in stream.events():
                now = time.perf_counter()
                if event.type == StreamEventType.READY:
                    result.ready = now - began
                elif event.type == StreamEventType.PARTIAL:
                    result.partials += 1
                    if result.first_partial is None and event.text and sent["first"]:
                        result.first_partial = now - sent["first"]
                    if sent["first"]:
                        played = now - sent["first"]
                        result.lags.append(max(0.0, played - event.audio_seconds))
                elif event.type == StreamEventType.ENDPOINT and sent["first"]:
                    spoken_end = sent["first"] + result.speech_seconds
                    result.endpoint_after_speech = now - spoken_end
                elif event.type == StreamEventType.FINAL:
                    result.final = event.text
                    if sent["finish"]:
                        result.final_after_finish = now - sent["finish"]
        except (InferError, OSError) as exc:
            result.error = str(exc)


def summary(results: Sequence[StreamResult]) -> dict[str, Any]:
    """The medians a report quotes, and the final's word error rate over every clip."""
    good = [r for r in results if not r.error]

    def median(values: list) -> Optional[float]:
        values = [v for v in values if v is not None]
        return _round(statistics.median(values)) if values else None

    words = sum(len(Scorer.words(r.expected)) for r in good)
    errors = sum(Scorer.edits(Scorer.words(r.expected), Scorer.words(r.final)) for r in good)
    return {"clips": len(results), "errors": len(results) - len(good),
            "ready_s": median([r.ready for r in good]),
            "first_partial_s": median([r.first_partial for r in good]),
            "partial_lag_p50_s": median([statistics.median(r.lags) for r in good if r.lags]),
            "endpoint_after_speech_s": median([r.endpoint_after_speech for r in good]),
            "final_after_finish_s": median([r.final_after_finish for r in good]),
            "final_wer": round(errors / words, 4) if words else None}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--key", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", default="", choices=("", "cpu", "gpu"))
    parser.add_argument("--language", default="")
    parser.add_argument("--voice", action="append", default=[],
                        help="a say voice (repeat; default Samantha)")
    parser.add_argument("--text", action="append", default=[],
                        help="a sentence to speak (repeat; default the clips' sentences)")
    parser.add_argument("--wav", help="a 16-bit mono WAV to stream instead")
    parser.add_argument("--expect", default="", help="what --wav says")
    parser.add_argument("--fast", action="store_true", help="send as fast as possible")
    parser.add_argument("--out", help="write the rows and summary as JSON")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    client = InferClient(args.url, args.key, mode=args.mode)
    bench = StreamBench(client, args.model, language=args.language, fast=args.fast)
    if args.wav:
        clips = [(Path(args.wav).read_bytes(), args.expect or args.wav, args.expect)]
    else:
        texts = args.text or ClipSet.load().sentences
        source = SayVoices()
        clips = [(source.speak(text, voice), text, text) for voice in args.voice or ["Samantha"]
                 for text in texts]
    results = [bench.run(wav, text, expected) for wav, text, expected in clips]
    report = {"model": args.model, "mode": args.mode, "language": args.language,
              "rows": [r.row() for r in results], "summary": summary(results)}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return 1 if any(r.error for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
