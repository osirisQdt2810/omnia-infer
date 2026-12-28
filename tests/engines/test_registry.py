"""An engine is one folder, ``engines/<kind>/backends/<name>/``, and nothing else: a made-up one of
every kind is laid into a copy of the package, and a server serves with each. No other file of the
package is written."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import omnia_infer
from omnia_infer.bootstrap.container import Container
from omnia_infer.client.inference import InferClient
from omnia_infer.client.schemas.openai.chat import ChatCompletionRequest, ChatMessage
from omnia_infer.client.schemas.openai.embeddings import EmbeddingRequest
from omnia_infer.client.schemas.openai.images import ImageRequest
from omnia_infer.client.schemas.openai.speech import SpeechRequest
from omnia_infer.client.schemas.openai.transcription import ActivityStart
from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.launch import EngineEnv
from tests.helpers import free_port

SOURCE = Path(omnia_infer.__file__).parent

#: The gateway's side of one with a worker of ours: ``engine.py``.
ENGINE = """
from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.{kind}.base import {base}

@register_engine("made_up_{kind}")
class MadeUpEngine({base}):
    label = "made up"
    worker = "MadeUp"
    builds = (PlatformBuild.locked(Mode.CPU, "made_up_{kind}"),)
"""
#: Kind -> what the gateway's side extends, and the worker's side: ``worker/__init__.py``.
WITH_A_WORKER = {
    "embeddings": ("EmbeddingEngine", """
from omnia_infer.engines.embeddings.worker.base import Embedder

class MadeUp(Embedder):
    def load(self): ...

    def embed(self, texts):
        return [[float(len(text)), 1.0] for text in texts]
"""),
    "image": ("ImageEngine", """
from omnia_infer.engines.image.worker.base import ImageGenerator

class Picture:
    def save(self, file, format):
        file.write(b"a picture")

class MadeUp(ImageGenerator):
    def load(self): ...

    def generate(self, prompt, width, height):
        return Picture()
"""),
    "ocr": ("OcrEngine", """
import sys
import types
from omnia_infer.engines.ocr.worker.base import PageReader
from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word

class Page:
    width, height, size = 100, 20, (100, 20)
    load = lambda self: None
    convert = lambda self, mode: self

class MadeUp(PageReader):
    name = "made_up"

    def load(self):
        # An engine's environment brings Pillow; the one this is run in has none.
        sys.modules["PIL"] = types.SimpleNamespace(
            Image=types.SimpleNamespace(open=lambda file: Page(), DecompressionBombError=OSError),
            ImageOps=types.SimpleNamespace(exif_transpose=lambda image: image),
            UnidentifiedImageError=OSError)

    def read(self, image, language):
        box = Box(0, 0, 100, 20)
        return (TextLine((Word("made", box, 1.0), Word("up", box, 1.0)), box, 1.0),)
"""),
    "stt": ("SpeechToTextEngine", """
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment

class MadeUp(Recogniser):
    def load(self): ...

    def samples_of(self, audio):
        return audio

    def recognise(self, samples, request):
        return Recognition((RecognisedSegment(0.0, 1.0, "made up"),), "en")
"""),
    "tts": ("TextToSpeechEngine", """
from omnia_infer.engines.tts.worker.base import Synthesizer

class MadeUp(Synthesizer):
    sample_rate = 16000

    def load(self): ...

    def speak(self, text, voice, *, speed):
        return text.upper().encode()
"""),
    "vad": ("VoiceActivityEngine", """
from omnia_infer.engines.vad.worker.base import DetectorState, VoiceDetector

class Heard(DetectorState):
    def probability(self, window):
        return 0.75

class MadeUp(VoiceDetector):
    name = "made_up"

    def load(self): ...

    def listen(self):
        return Heard()
"""),
}
#: One that starts a server of its own, as the engines that write text do.
WITH_A_SERVER = {"engine.py": """
from pathlib import Path
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.text.base import TextEngine

@register_engine("made_up_text")
class MadeUpEngine(TextEngine):
    label = "made up"

    def launch(self, model, device, env, port):
        return WorkerLaunch((str(env.python), str(Path(__file__).with_name("server.py")),
                             str(port)))
""", "server.py": """
import json
import sys
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.answer({"ok": True})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.answer({"id": "1", "object": "chat.completion", "created": 0, "model": "m",
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "made up"}}]})

    def answer(self, reply):
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

TCPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""}


def _files(kind: str) -> dict[str, str]:
    """All there is of the made-up engine of ``kind``."""
    if kind not in WITH_A_WORKER:
        return {"__init__.py": "", **WITH_A_SERVER}
    base, worker = WITH_A_WORKER[kind]
    return {"__init__.py": "", "engine.py": ENGINE.format(kind=kind, base=base),
            "worker/__init__.py": worker}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Asks a server that runs from the copy, one hand-written model an engine."""
    here = tmp_path_factory.mktemp("one-folder")
    package = here / "omnia_infer"
    shutil.copytree(SOURCE, package, ignore=shutil.ignore_patterns("__pycache__"))
    config = ""
    for kind in (k.value for k in Kind):
        for name, text in _files(kind).items():
            file = package / "engines" / kind / "backends" / f"made_up_{kind}" / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        config += (f'[[models]]\nid = "my-{kind}"\nkind = "{kind}"\n'
                   f'engine = "made_up_{kind}"\nprobe = "cpu"\n')
        config += 'options = {model = "m"}\n' if kind == "stt" else ""
    home, port = here / "home", free_port()
    home.mkdir()
    (home / "config.toml").write_text(config, encoding="utf-8")
    token = Container(home).tokens.issue("made-up")
    with open(here / "serve.log", "wb") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "omnia_infer", "serve", "--home", str(home), "--port",
             str(port)], stdout=log, stderr=log, cwd=here,
            env={**os.environ, "PYTHONPATH": str(here)})
        asking = InferClient(f"http://127.0.0.1:{port}", token)
        try:
            _until_up(asking, server, here / "serve.log")
            yield asking
        finally:
            server.terminate()
            server.wait(20)


def _until_up(client: InferClient, server: subprocess.Popen, log: Path) -> None:
    for _ in range(150):
        assert server.poll() is None, log.read_text("utf-8")
        try:
            client.health()
            return
        except Exception:  # noqa: BLE001 - not yet
            time.sleep(0.1)
    raise AssertionError(log.read_text("utf-8"))


def _listen(client: InferClient) -> float:
    stream = client.stream_activity(ActivityStart(model="my-vad"))
    try:
        stream.send_audio(bytes(2 * 512))
        return next(e for e in stream.events() if e.type == "activity").probabilities[0]
    finally:
        stream.close()


#: Kind -> what is asked of its engine, and what it answers.
ASKED = {
    "text": (lambda c: c.chat(ChatCompletionRequest("my-text", (ChatMessage("user", "hi"),)))
             .choices[0].message.content, "made up"),
    "embeddings": (lambda c: c.embed(EmbeddingRequest("my-embeddings", "word")).data[0].embedding,
                   (4.0, 1.0)),
    "image": (lambda c: base64.b64decode(
        c.images(ImageRequest("my-image", "a cup")).data[0].b64_json), b"a picture"),
    "ocr": (lambda c: c.ocr("my-ocr", b"a page").text, "made up"),
    "stt": (lambda c: c.transcribe("my-stt", b"some audio").text, "made up"),
    "tts": (lambda c: c.speak(SpeechRequest("my-tts", "hello", response_format="pcm")),
            b"HELLO"),
    "vad": (_listen, 0.75),
}


@pytest.mark.skipif(not EngineEnv(Path(sys.exec_prefix), Path()).installed,
                    reason="an engine nobody prepared runs in the server's own environment, which "
                           "has to be a venv on Windows")
@pytest.mark.parametrize("kind", [kind.value for kind in Kind])
def test_an_engine_serves_from_its_folder_alone(client, kind):
    ask, answer = ASKED[kind]
    assert ask(client) == answer
