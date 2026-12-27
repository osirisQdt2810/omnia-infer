"""``python -m omnia_infer.engines.worker``, as a process of its own: what its command line becomes,
``/health`` while the model loads, and a model that cannot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import omnia_infer
from omnia_infer.core.process.loopback_port import LoopbackPort

#: An engine's worker side, in a module of its own: it answers with what it was told.
ENGINE = textwrap.dedent('''
    import dataclasses, json, time
    from omnia_infer.engines.worker.base import EngineWorker

    @dataclasses.dataclass(frozen=True)
    class Options:
        model: str
        voice: str = "own"
        pace: int = 1

        def __post_init__(self):
            if not self.model:
                raise ValueError("no model to serve")

    @dataclasses.dataclass(frozen=True)
    class Settings(Options):
        device: str = "cpu"

    class Echo(EngineWorker):
        Settings = Settings
        loaded = False

        def load(self):
            if self.settings.voice == "missing":
                raise FileNotFoundError("no such voice")
            while not (self.model_dir / "go").exists():
                time.sleep(0.01)
            self.loaded = True

        def describe(self):
            return f"on {self.settings.device}"

        def api(self):
            return WorkerApi(self)

    class WorkerApi:
        def __init__(self, worker):
            self.worker = worker

        def ready(self):
            return self.worker.loaded

        def handle(self, method, path, headers, body):
            told = {"id": self.worker.model_id, **dataclasses.asdict(self.worker.settings)}
            return 200, json.dumps(told).encode(), "application/json"
''')


class _Process:
    def __init__(self, folder: Path, *said: str) -> None:
        (folder / "echo_engine.py").write_text(ENGINE, encoding="utf-8")
        self.url = f"http://127.0.0.1:{(port := LoopbackPort.any_free())}"
        paths = os.pathsep.join([str(Path(omnia_infer.__file__).parents[1]), str(folder)])
        self.process = subprocess.Popen(
            [sys.executable, "-m", "omnia_infer.engines.worker", "echo_engine:Echo", "--model-id",
             "m", "--model-dir", str(folder), "--port", str(port), *said],
            env={**os.environ, "PYTHONPATH": paths}, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8")

    def get(self, path: str) -> tuple[int, dict]:
        """The answer, once it listens."""
        deadline = time.monotonic() + 60
        while True:
            try:
                with urllib.request.urlopen(self.url + path, timeout=10) as reply:
                    return reply.status, json.load(reply)
            except urllib.error.HTTPError as refused:
                return refused.code, json.load(refused)
            except OSError:
                if time.monotonic() > deadline or self.process.poll() is not None:
                    raise
                time.sleep(0.02)

    def end(self) -> str:
        """Its log, once it has ended."""
        self.process.terminate()
        return self.process.communicate(timeout=30)[0]


def test_it_answers_while_the_model_loads_and_is_told_what_the_command_line_says(tmp_path):
    engine = _Process(tmp_path, "--settings", '{"pace": 3, "device": "cuda"}')
    try:
        assert engine.get("/health")[0] == 503
        (tmp_path / "go").touch()
        while engine.get("/health")[0] != 200:
            time.sleep(0.02)
        assert engine.get("/told") == (200, {"id": "m", "model": str(tmp_path), "voice": "own",
                                             "pace": 3, "device": "cuda"})
    finally:
        log = engine.end()
    assert "[m] loaded (on cuda)" in log


def test_a_model_that_cannot_load_says_why_and_ends_the_process(tmp_path):
    engine = _Process(tmp_path, "--settings", '{"voice": "missing"}')
    log = engine.process.communicate(timeout=60)[0]
    assert engine.process.returncode == 1
    assert "[m] could not load: FileNotFoundError: no such voice" in log


@pytest.mark.parametrize("told, why", [('{"tempo": 3}', "tempo"), ("{nope", "--settings")])
def test_what_its_setup_does_not_hold_stops_it_at_once(tmp_path, told, why):
    engine = _Process(tmp_path, "--settings", told)
    log = engine.process.communicate(timeout=60)[0]
    assert engine.process.returncode not in (0, None) and why in log
