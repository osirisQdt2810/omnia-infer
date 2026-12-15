#!/usr/bin/env python3
"""Measure the speech models on a Mac (1.2, D45, D46): accuracy, latency and peak memory per
variant and mode, and the fit check of each variant's declared need.

    python -m scripts.bench.stt_models --home <bench home> --models installed \\
        --modes cpu,gpu --runs 3 --check-fit --out stt-bench.json

The home is the script's own: the models are prepared and fetched there first (``omnia-infer
models prepare/fetch <id> --mode <mode>``). It starts ``omnia-infer serve`` on it (or talks to
``--url`` with ``--key``), and for each installed variant and mode it sends every clip of
``stt_clips.toml``, spoken at run time by a TTS voice (macOS's ``say``, or the gateway's own
``/v1/audio/speech`` with ``--tts gateway``): single words, sentences, a word spoken where
another was expected, and a 30 s and a 90 s take. ``--recordings DIR`` adds a folder of one's
own clips (``labels.toml``: ``[[take]] file``, ``expected``), never committed.

Per variant and mode: the first answer's seconds (a cold load), then each clip ``--runs`` times
warm (latency p50 and p95, and the real-time factor); for a word model the exact-word rate on
single words and the word error rate on sentences, with and without a ``prompt`` where the model
has that capability (``--prompt-variants``); for a phoneme model the phoneme error rate against
the server's own reference phonemes (stress marks dropped). Then the worker's lifetime peak
footprint (``PeakFootprint``: Metal's buffers count) against its ``needs_mib`` from
``/admin/models``: ``--check-fit`` exits 1 when a peak is above it, warns when the peak x 1.15
is, and prints the need the 0.20 rule suggests (peak x 1.15, rounded up to 100 MiB). ``--json``
re-renders the table from an earlier run's file.
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.bench.memory import PeakFootprint  # noqa: E402

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

CLIPS = Path(__file__).with_name("stt_clips.toml")
#: macOS voices that read English generically (US, UK and Australian).
SAY_VOICES = ("Samantha", "Daniel", "Karen")
#: The prompt a word model is given in a ``--prompt-variants`` run: Omnia's own frame (its
#: ``RecognitionHint``) around the expected text.
PROMPT = "English vocabulary practice. Expected answer: {text}."


@dataclasses.dataclass(frozen=True)
class Clip:
    """One spoken clip: what it says (``text``), what the learner meant (``expected``: the
    reference for a phoneme model; ``text`` unless it is a mismatch), and its audio."""

    id: str
    kind: str
    text: str
    expected: str
    audio: bytes = dataclasses.field(repr=False, default=b"")


class ClipSource(abc.ABC):
    """A TTS voice that speaks the bench's texts."""

    @abc.abstractmethod
    def speak(self, text: str, voice: str) -> bytes:
        """``text`` read by ``voice``, as 16 kHz WAV bytes."""


class SayVoices(ClipSource):
    """macOS's own ``say``, converted to 16 kHz WAV with ``afconvert`` (both ship with macOS)."""

    def speak(self, text: str, voice: str) -> bytes:
        with tempfile.TemporaryDirectory() as scratch:
            aiff, wav = Path(scratch) / "clip.aiff", Path(scratch) / "clip.wav"
            subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff),
                            str(wav)], check=True)
            return wav.read_bytes()


class GatewayVoices(ClipSource):
    """The bench gateway's own ``/v1/audio/speech`` (Kokoro's voices: ``af_heart``...)."""

    def __init__(self, gateway: "Gateway", model: str = "kokoro-82m") -> None:
        self.gateway = gateway
        self.model = model

    def speak(self, text: str, voice: str) -> bytes:
        body = json.dumps({"model": self.model, "voice": voice, "input": text,
                           "response_format": "wav"}).encode()
        return self.gateway.post("/v1/audio/speech", body, "application/json", mode="cpu")[0]


class ClipSet:
    """The texts of ``stt_clips.toml``, spoken into clips by a source."""

    def __init__(self, data: dict) -> None:
        self.words: list[str] = list(data.get("words", ()))
        self.sentences: list[str] = list(data.get("sentences", ()))
        self.long: dict[str, str] = {k: " ".join(v.split()) for k, v in
                                     dict(data.get("long", {})).items()}
        self.mismatches = [(m["spoken"], m["expected"]) for m in data.get("mismatch", ())]

    @classmethod
    def load(cls, path: Path = CLIPS) -> "ClipSet":
        return cls(tomllib.loads(path.read_text(encoding="utf-8")))

    def texts(self, voices: Sequence[str]) -> list[tuple[str, str, str, str, str]]:
        """``(id, kind, spoken text, expected text, voice)`` for every clip: each short text
        in every voice, the long takes in the first voice only."""
        out = []
        for voice in voices:
            out += [(f"{voice}:{w}", "word", w, w, voice) for w in self.words]
            out += [(f"{voice}:s{i}", "sentence", s, s, voice)
                    for i, s in enumerate(self.sentences)]
            out += [(f"{voice}:{s}>{e}", "mismatch", s, e, voice) for s, e in self.mismatches]
        out += [(f"{voices[0]}:{name}", "long", text, text, voices[0])
                for name, text in self.long.items()]
        return out

    def clips(self, source: ClipSource, voices: Sequence[str]) -> list[Clip]:
        return [Clip(cid, kind, text, expected, source.speak(text, voice))
                for cid, kind, text, expected, voice in self.texts(voices)]


class RecordingSet:
    """A folder of one's own takes and its ``labels.toml`` (``[[take]] file``, ``expected``):
    each a clip of kind ``recording``; a take with no expected text is transcribed but not
    scored."""

    @staticmethod
    def clips(folder: Path) -> list[Clip]:
        labels = tomllib.loads((folder / "labels.toml").read_text(encoding="utf-8"))
        return [Clip(f"rec:{take['file']}", "recording", take.get("expected", ""),
                     take.get("expected", ""), (folder / take["file"]).read_bytes())
                for take in labels.get("take", ())]


class Scorer:
    """Accuracy, the same way for every model: words and phonemes normalised, then edit
    distance."""

    _WORD = re.compile(r"[a-z0-9']+")
    #: What a phoneme comparison ignores: stress and syllable marks, tie bars.
    _MARKS = str.maketrans("", "", "ˈˌ.͜͡")

    @classmethod
    def words(cls, text: str) -> list[str]:
        return cls._WORD.findall(text.lower().replace("’", "'"))

    @classmethod
    def phones(cls, symbols: Sequence[str]) -> list[str]:
        return [p for p in (s.translate(cls._MARKS) for s in symbols) if p]

    @staticmethod
    def edits(a: Sequence[str], b: Sequence[str]) -> int:
        """The Levenshtein distance between two sequences."""
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        return row[-1]

    @classmethod
    def error_rate(cls, reference: Sequence[str], heard: Sequence[str]) -> float:
        """Edits per reference unit (1.0 for anything heard against an empty reference)."""
        if not reference:
            return 0.0 if not heard else 1.0
        return round(cls.edits(reference, heard) / len(reference), 4)

    @classmethod
    def wer(cls, reference: str, heard: str) -> float:
        return cls.error_rate(cls.words(reference), cls.words(heard))

    @classmethod
    def exact(cls, reference: str, heard: str) -> bool:
        return cls.words(reference) == cls.words(heard)

    @classmethod
    def per(cls, reference: Sequence[Sequence[str]], heard: Sequence[str]) -> float:
        """The phoneme error rate of ``heard`` against the reference words' phonemes."""
        return cls.error_rate(cls.phones([p for word in reference for p in word]),
                              cls.phones(heard))


@dataclasses.dataclass(frozen=True)
class FitVerdict:
    """One variant's measured peak against its declared need (D42/D35's rule)."""

    model: str
    mode: str
    peak_mib: float
    needs_mib: int

    @property
    def suggested_mib(self) -> int:
        return math.ceil(self.peak_mib * 1.15 / 100) * 100

    @property
    def status(self) -> str:
        """``fail``: the peak is above the need; ``warn``: within it, but not with 15% to
        spare; ``ok``."""
        if self.peak_mib > self.needs_mib:
            return "fail"
        return "warn" if self.peak_mib * 1.15 > self.needs_mib else "ok"


class Gateway:
    """The bench's gateway: a URL and a token."""

    def __init__(self, url: str, key: str) -> None:
        self.url = url.rstrip("/")
        self.key = key

    def post(self, path: str, body: bytes, content_type: str, mode: str = "",
             timeout: float = 900.0) -> tuple[bytes, float]:
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": content_type}
        if mode:
            headers["X-Omnia-Mode"] = mode
        request = urllib.request.Request(self.url + path, body, headers, method="POST")
        began = time.monotonic()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), time.monotonic() - began

    def get(self, path: str) -> Any:
        request = urllib.request.Request(self.url + path,
                                         headers={"Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    def transcribe(self, model: str, mode: str, audio: bytes,
                   fields: dict[str, str]) -> tuple[dict, float]:
        """One ``verbose_json`` transcription with word timestamps, and its seconds."""
        boundary = uuid.uuid4().hex
        parts = [("model", model), ("response_format", "verbose_json"),
                 ("timestamp_granularities[]", "word"), *fields.items()]
        body = b"".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                        f"{v}\r\n".encode() for k, v in parts)
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                 "filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
        body += audio + f"\r\n--{boundary}--\r\n".encode()
        raw, seconds = self.post("/v1/audio/transcriptions", body,
                                 f"multipart/form-data; boundary={boundary}", mode=mode)
        return json.loads(raw), seconds

    def stop_all(self) -> None:
        self.post("/admin/stop", b"{}", "application/json")

    def variants(self, modes: Sequence[str]) -> list[tuple[str, str, int, tuple[str, ...]]]:
        """``(model, mode, needs_mib, capabilities)`` of every installed speech variant."""
        listing = self.get("/admin/models?kind=stt")
        return [(m["id"], mode, int(state.get("needs_mib", 0)),
                 tuple(m.get("capabilities", ())))
                for m in listing.get("models", ()) for mode, state in m["modes"].items()
                if mode in modes and state.get("installed") and state.get("supported")]


@dataclasses.dataclass
class Row:
    """One clip through one variant (one warm run, or the cold first one)."""

    model: str
    mode: str
    clip: str
    kind: str
    prompt: bool
    expected: str
    text: str
    confidence: Optional[float]
    seconds: float
    audio_seconds: float
    error: Optional[float] = None
    exact: Optional[bool] = None
    phonemes: list[str] = dataclasses.field(default_factory=list)
    reference: list[list[str]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class VariantResult:
    model: str
    mode: str
    needs_mib: int
    capabilities: tuple[str, ...]
    load_s: float = 0.0
    peak_mib: Optional[float] = None
    rows: list[Row] = dataclasses.field(default_factory=list)

    @property
    def hears_phonemes(self) -> bool:
        return "phonemes" in self.capabilities

    def summary(self, prompt: bool = False) -> dict[str, Any]:
        rows = [r for r in self.rows if r.prompt == prompt and r.kind != "cold"]
        words = [r for r in rows if r.kind in ("word", "recording") and r.exact is not None]
        sentences = [r for r in rows if r.kind in ("sentence", "long") and r.error is not None]
        phones = [r for r in rows if self.hears_phonemes and r.error is not None]
        latencies = sorted(r.seconds for r in rows if r.kind in ("word", "sentence"))
        rtf = [r.seconds / r.audio_seconds for r in rows
               if r.audio_seconds and r.kind in ("sentence", "long")]
        return {
            "word_exact": _mean([r.exact for r in words]) if words else None,
            "wer": _mean([r.error for r in sentences]) if sentences and not phones else None,
            "per": _mean([r.error for r in phones]) if phones else None,
            "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
            "latency_p95_s": round(latencies[min(len(latencies) - 1,
                                                 int(0.95 * len(latencies)))], 3)
            if latencies else None,
            "rtf": round(statistics.median(rtf), 4) if rtf else None,
        }

    def fit(self) -> Optional[FitVerdict]:
        if self.peak_mib is None:
            return None
        return FitVerdict(self.model, self.mode, self.peak_mib, self.needs_mib)


def _mean(values: Sequence[Any]) -> float:
    return round(sum(float(v) for v in values) / len(values), 4)


def _audio_seconds(wav: bytes) -> float:
    """A 16-bit PCM WAV's length (its data chunk at the rate in its header); 0 if unreadable."""
    import io
    import wave

    try:
        with wave.open(io.BytesIO(wav)) as clip:
            return clip.getnframes() / clip.getframerate()
    except (wave.Error, EOFError):
        return 0.0


class SttBench:
    """Every variant in turn: a cold first answer, the clips warm, the peak, then a stop."""

    def __init__(self, gateway: Gateway, clips: Sequence[Clip], *, runs: int = 3,
                 prompt_variants: bool = False,
                 peak: Callable[[str], Optional[float]] = lambda model: None,
                 log: Callable[[str], None] = lambda line: print(line, file=sys.stderr)) -> None:
        self.gateway = gateway
        self.clips = list(clips)
        self.runs = runs
        self.prompt_variants = prompt_variants
        self.peak = peak
        self.log = log

    def run(self, variants: Sequence[tuple[str, str, int, tuple[str, ...]]]
            ) -> list[VariantResult]:
        out = []
        for model, mode, needs, capabilities in variants:
            self.gateway.stop_all()
            result = VariantResult(model, mode, needs, capabilities)
            self.log(f"{model} ({mode})")
            first = self.clips[0]
            result.load_s = round(self._row(result, first, False, kind="cold").seconds, 2)
            prompts = [False, True] if self.prompt_variants and "prompt" in capabilities \
                else [False]
            for _ in range(self.runs):
                for clip in self.clips:
                    for prompt in prompts:
                        self._row(result, clip, prompt)
            result.peak_mib = self.peak(model)
            out.append(result)
        self.gateway.stop_all()
        return out

    def _row(self, result: VariantResult, clip: Clip, prompt: bool, kind: str = "") -> Row:
        fields = {"language": "en"}
        if result.hears_phonemes:
            if clip.expected:
                fields["reference_text"] = clip.expected
        elif prompt and clip.expected:
            fields["prompt"] = PROMPT.format(text=clip.expected)
        reply, seconds = self.gateway.transcribe(result.model, result.mode, clip.audio, fields)
        text = str(reply.get("text", ""))
        row = Row(result.model, result.mode, clip.id, kind or clip.kind, prompt, clip.expected,
                  text, reply.get("confidence"), round(seconds, 3), _audio_seconds(clip.audio))
        if result.hears_phonemes:
            row.phonemes = text.split()
            row.reference = [list(w.get("phonemes", ())) for w in
                             reply.get("reference_phonemes", ())]
            row.error = Scorer.per(row.reference, row.phonemes)
        elif not clip.text:
            pass  # a recording with no expected text: its transcript only
        elif row.kind in ("word", "recording", "mismatch"):
            row.exact = Scorer.exact(clip.text, text)
        else:
            row.error = Scorer.wer(clip.text, text)
        result.rows.append(row)
        return row


class Report:
    """The results as a table (and the fit verdicts under it)."""

    def __init__(self, results: Sequence[VariantResult]) -> None:
        self.results = list(results)

    def table(self) -> str:
        lines = ["| model | mode | words exact | WER | PER | p50 s | p95 s | RTF | load s | "
                 "peak MiB | needs MiB | fit |", "|---" * 12 + "|"]
        for r in self.results:
            for prompt in ([False, True] if any(row.prompt for row in r.rows) else [False]):
                s = r.summary(prompt)
                fit = r.fit()
                lines.append("| " + " | ".join(str(v) for v in (
                    r.model + (" +prompt" if prompt else ""), r.mode, _pct(s["word_exact"]),
                    _pct(s["wer"]), _pct(s["per"]), s["latency_p50_s"], s["latency_p95_s"],
                    s["rtf"], r.load_s, round(r.peak_mib) if r.peak_mib else "-", r.needs_mib,
                    f"{fit.status} (suggest {fit.suggested_mib})" if fit else "-")) + " |")
        return "\n".join(lines)

    def fits(self) -> list[FitVerdict]:
        return [f for f in (r.fit() for r in self.results) if f is not None]

    def to_json(self) -> list[dict]:
        return [{**dataclasses.asdict(r), "summary": r.summary(),
                 "summary_prompt": r.summary(True)} for r in self.results]

    @staticmethod
    def from_json(rows: list[dict]) -> "Report":
        results = []
        for item in rows:
            item = {k: v for k, v in item.items() if not k.startswith("summary")}
            item["rows"] = [Row(**row) for row in item["rows"]]
            item["capabilities"] = tuple(item["capabilities"])
            results.append(VariantResult(**item))
        return Report(results)


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


class ServedHome:
    """``omnia-infer serve`` on the bench home, with a token of its own."""

    def __init__(self, home: Path, port: int,
                 cli: Sequence[str] = (sys.executable, "-m", "omnia_infer")) -> None:
        self.home, self.port, self.cli = home, port, tuple(cli)
        self.process: Optional[subprocess.Popen] = None

    def start(self) -> Gateway:
        issued = subprocess.run([*self.cli, "token", "issue", f"bench-stt-{int(time.time())}",
                                 "--admin", "--home", str(self.home)],
                                capture_output=True, text=True, check=True)
        gateway = Gateway(f"http://127.0.0.1:{self.port}", issued.stdout.split()[0])
        self.process = subprocess.Popen([*self.cli, "serve", "--home", str(self.home),
                                         "--port", str(self.port)],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            try:
                with urllib.request.urlopen(gateway.url + "/health", timeout=2):
                    return gateway
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"omnia-infer serve did not answer on {gateway.url}")

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            self.process.wait(timeout=60)
            self.process = None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.bench.stt_models")
    parser.add_argument("--home", type=Path, help="the bench home (serve is started on it)")
    parser.add_argument("--port", type=int, default=8798)
    parser.add_argument("--url", default="", help="a gateway already serving (with --key)")
    parser.add_argument("--key", default="")
    parser.add_argument("--models", default="installed",
                        help='"installed", or ids and modes: "moonshine-base:cpu,..."')
    parser.add_argument("--modes", default="cpu,gpu")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tts", choices=("say", "gateway"), default="say")
    parser.add_argument("--voices", default="", help="comma-separated; the source's defaults")
    parser.add_argument("--recordings", type=Path, help="a folder of one's own takes")
    parser.add_argument("--only-recordings", action="store_true")
    parser.add_argument("--prompt-variants", action="store_true")
    parser.add_argument("--check-fit", action="store_true")
    parser.add_argument("--out", type=Path, help="write the results here as JSON")
    parser.add_argument("--json", type=Path, help="re-render an earlier run's file")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.json:
        report = Report.from_json(json.loads(args.json.read_text(encoding="utf-8")))
        print(report.table())
        return 1 if args.check_fit and any(f.status == "fail" for f in report.fits()) else 0
    served = ServedHome(args.home, args.port) if args.home else None
    gateway = served.start() if served else Gateway(args.url, args.key)
    try:
        modes = args.modes.split(",")
        variants = gateway.variants(modes)
        if args.models != "installed":
            wanted = {tuple(item.split(":")) for item in args.models.split(",")}
            variants = [v for v in variants if (v[0], v[1]) in wanted]
        source: ClipSource = GatewayVoices(gateway) if args.tts == "gateway" else SayVoices()
        voices = args.voices.split(",") if args.voices else (
            ("af_heart", "am_michael", "bf_emma") if args.tts == "gateway" else SAY_VOICES)
        clips = [] if args.only_recordings else ClipSet.load().clips(source, voices)
        if args.recordings:
            clips += RecordingSet.clips(args.recordings)
        results = SttBench(gateway, clips, runs=args.runs, prompt_variants=args.prompt_variants,
                           peak=lambda model: PeakFootprint.mib(
                               PeakFootprint.worker_pid(model) or -1)).run(variants)
    finally:
        if served:
            served.stop()
    report = Report(results)
    if args.out:
        args.out.write_text(json.dumps(report.to_json(), indent=1, ensure_ascii=False))
    print(report.table())
    failed = [f for f in report.fits() if f.status == "fail"]
    for fit in report.fits():
        if fit.status != "ok":
            print(f"{fit.status}: {fit.model} ({fit.mode}) peaked at {fit.peak_mib:.0f} MiB "
                  f"against {fit.needs_mib}; suggested {fit.suggested_mib}", file=sys.stderr)
    return 1 if args.check_fit and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
