"""The managed-install commands: ``init``, ``engines fetch``, ``models fetch``, ``token adopt``
and ``serve --mode --exit-with-stdin``, as a client (Omnia) runs them."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from omnia_infer import cli
from omnia_infer.config import ModelChoice
from omnia_infer.managed import FetchError, Installer, ManagedHome
from omnia_infer.managed.llama_server import shown
from omnia_infer.server.access.tokens import TokenStore
from tests.helpers import free_port

TOKEN = "omnia-" + "k" * 40


def _adopt(home, monkeypatch, token=TOKEN, *extra):
    monkeypatch.setattr(sys, "stdin", io.StringIO(token + "\n"))
    return cli.main(["token", "adopt", "omnia", "--home", str(home), *extra])


class TestTokenAdopt:
    def test_the_hash_is_stored_and_nothing_is_printed(self, tmp_path, monkeypatch, capsys):
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin") == 0
        out, err = capsys.readouterr()
        assert out == "" and err == ""
        store = TokenStore(tmp_path / "state" / "tokens.json")
        assert store.verify(TOKEN).name == "omnia" and not store.verify(TOKEN).admin
        assert TOKEN not in (tmp_path / "state" / "tokens.json").read_text(encoding="utf-8")

    def test_the_token_is_never_taken_from_the_command_line(self, tmp_path, monkeypatch, capsys):
        assert _adopt(tmp_path, monkeypatch) == 2
        assert "--stdin" in capsys.readouterr().err
        assert not (tmp_path / "state" / "tokens.json").exists()

    @pytest.mark.parametrize("token", ["short", "", "omnia-" + "k" * 20 + " " + "k" * 20])
    def test_a_weak_or_malformed_token_is_refused(self, tmp_path, monkeypatch, capsys, token):
        assert _adopt(tmp_path, monkeypatch, token, "--stdin") == 1
        assert token not in capsys.readouterr().err or not token

    def test_adopting_the_same_token_twice_is_safe(self, tmp_path, monkeypatch):
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin") == 0
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin") == 0

    def test_admin_upgrades_the_same_token_in_place(self, tmp_path, monkeypatch):
        """How a client gives its existing key the admin scope: the same name, the same token."""
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin") == 0
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin", "--admin") == 0
        store = TokenStore(tmp_path / "state" / "tokens.json")
        assert store.verify(TOKEN).admin and len(store.names()) == 1

    def test_a_name_already_taken_must_be_revoked_first(self, tmp_path, monkeypatch, capsys):
        """Silently kept, the old token would answer, and the new one get a 401."""
        assert _adopt(tmp_path, monkeypatch, TOKEN, "--stdin") == 0
        assert _adopt(tmp_path, monkeypatch, TOKEN + "x", "--stdin") == 1
        assert "revoke it first" in capsys.readouterr().err
        assert cli.main(["token", "revoke", "omnia", "--home", str(tmp_path)]) == 0
        assert _adopt(tmp_path, monkeypatch, TOKEN + "x", "--stdin") == 0


class TestFetching:
    @pytest.fixture
    def installer(self, monkeypatch):
        calls = []

        class Fake:
            def engine(self, backend, progress):
                calls.append(("engine", backend))
                progress("llama.zip")(10, 10)
                return Path("bin") / "llama-server"

            def model(self, model_id, progress):
                calls.append(("model", model_id))
                raise FetchError("m.gguf is not the pinned file")

            def gpu_libs(self, progress):
                calls.append(("gpu_libs",))
                progress("cublas.whl")(5, 5)
                return Path("bin") / "cuda-libs" / "cublas-12.8.4.1"

        monkeypatch.setattr(Installer, "here", lambda home: Fake())
        return calls

    def test_engines_fetch_reports_json_lines_then_ready(self, tmp_path, capsys, installer):
        assert cli.main(["engines", "fetch", "llamacpp", "--home", str(tmp_path),
                         "--backend", "vulkan"]) == 0
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert events[0] == {"event": "download", "name": "llama.zip", "done": 10, "total": 10}
        assert events[-1] == {"event": "ready", "path": str(Path("bin") / "llama-server")}
        assert installer == [("engine", "vulkan")]

    def test_a_failed_fetch_is_a_json_error_and_exit_code_1(self, tmp_path, capsys, installer):
        assert cli.main(["models", "fetch", "m", "--home", str(tmp_path)]) == 1
        out, err = capsys.readouterr()
        assert json.loads(out.splitlines()[-1]) == {"event": "error", "code": "fetch_failed",
                                                    "message": "m.gguf is not the pinned file"}
        assert "not the pinned file" in err

    def test_engines_fetch_cuda_libs_needs_no_backend(self, tmp_path, capsys, installer):
        assert cli.main(["engines", "fetch", "cuda-libs", "--home", str(tmp_path)]) == 0
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert events[-1]["event"] == "ready" and installer == [("gpu_libs",)]

    def test_llamacpp_without_a_backend_is_a_usage_mistake(self, tmp_path, capsys, installer):
        assert cli.main(["engines", "fetch", "llamacpp", "--home", str(tmp_path)]) == 2
        assert installer == []

    def test_an_unknown_backend_is_a_usage_mistake(self, tmp_path):
        with pytest.raises(SystemExit) as done:
            cli.main(["engines", "fetch", "llamacpp", "--home", str(tmp_path), "--backend", "x"])
        assert done.value.code == 2


class TestInit:
    def test_it_writes_the_config_and_says_where_it_listens(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--model",
                         "qwen3-1.7b-q4_k_m", "--port", "18741"]) == 0
        said = json.loads(capsys.readouterr().out)
        assert said["port"] == 18741 and said["mode"] == "cpu" and said["backend"] == "cpu"
        assert Path(said["config"]) == tmp_path.resolve() / "config.toml"
        assert ManagedHome(tmp_path).mode() == "cpu"

    def test_an_unknown_model_is_refused(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--model",
                         "nope"]) == 1
        assert "no pinned model 'nope'" in capsys.readouterr().err

    def test_a_home_needs_no_model(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu"]) == 0
        said = json.loads(capsys.readouterr().out)
        assert (said["text"], said["stt"], said["engine_ports"]) == ("", [], {})
        assert ManagedHome(tmp_path).selection().mode == ""  # no model: its probe says
        assert ManagedHome(tmp_path).mode() == "cpu"

    def test_a_new_home_needs_a_mode(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path)]) == 1
        assert "pass --mode" in capsys.readouterr().err

    def test_rerunning_it_keeps_the_mode_and_models_and_picks_new_engine_ports(self, tmp_path,
                                                                              capsys):
        home = str(tmp_path)
        assert cli.main(["init", "--home", home, "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m", "--port", "18741", "--shared"]) == 0
        first = json.loads(capsys.readouterr().out)
        assert cli.main(["init", "--home", home]) == 0
        again = json.loads(capsys.readouterr().out)
        assert (again["mode"], again["text"], again["port"], again["shared"]) == (
            "cpu", "qwen3-1.7b-q4_k_m", 18741, True)
        assert again["engine_port"] != first["engine_port"]

    def test_an_empty_text_clears_the_model(self, tmp_path, capsys):
        home = str(tmp_path)
        assert cli.main(["init", "--home", home, "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m"]) == 0
        assert cli.main(["init", "--home", home, "--text", ""]) == 0
        assert ManagedHome(tmp_path).selection().text is None

    def test_a_model_may_be_given_with_its_mode(self, tmp_path, capsys):
        """CPU only here: CI runners have no GPU (the GPU side is ManagedInit's tests)."""
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m:cpu", "--stt", "whisper-small.en:cpu"]) == 0
        said = json.loads(capsys.readouterr().out)
        assert said["choices"] == {"text": {"model": "qwen3-1.7b-q4_k_m", "mode": "cpu"},
                                   "stt": [{"model": "whisper-small.en", "mode": "cpu"}]}
        assert (said["mode"], said["text"], said["stt"]) == ("cpu", "qwen3-1.7b-q4_k_m",
                                                             ["whisper-small.en"])

    def test_a_mode_that_is_not_one_is_refused(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m:fast"]) == 1
        assert "must be cpu or gpu" in capsys.readouterr().err

    def test_a_0_3_home_is_upgraded_keeping_its_mode_and_model(self, tmp_path, capsys):
        _write_home(tmp_path, free_port(), free_port())
        text = (tmp_path / "config.toml").read_text(encoding="utf-8").replace(
            'id = "m"', 'id = "qwen3-1.7b-q4_k_m"')
        (tmp_path / "config.toml").write_text(text, encoding="utf-8")
        assert cli.main(["init", "--home", str(tmp_path)]) == 0
        selection = ManagedHome(tmp_path).selection()
        assert (selection.mode, selection.text) == ("cpu", ModelChoice("qwen3-1.7b-q4_k_m",
                                                                       "cpu"))


class TestInitWithTheOperatorsLlamaServer:
    """``init --llamacpp-binary PATH``: run once as it is set, then kept by every later init."""

    @pytest.fixture
    def runs(self, monkeypatch):
        import omnia_infer.managed.llama_server.llama_server_check as llama_server

        said = {"output": b"version: 1.0.0-dev (build 1, commit 9183a55)\n", "code": 0}
        calls = []

        def run(argv, **kw):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, said["code"], said["output"])

        monkeypatch.setattr(llama_server, "DEFAULT_CHECK", llama_server.LlamaServerCheck(run))
        return said, calls

    @staticmethod
    def _server(tmp_path):
        server = tmp_path / "bin" / "llama-server"
        server.parent.mkdir(parents=True)
        server.write_bytes(b"\x7fELF ggml_cuda_init")
        server.chmod(0o755)
        return server

    def test_it_is_checked_written_and_reported(self, tmp_path, capsys, runs):
        server = self._server(tmp_path)
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m", "--llamacpp-binary", str(server)]) == 0
        said = json.loads(capsys.readouterr().out)
        assert said["llamacpp"] == {"installed": True, "source": "local", "path": shown(server),
                                    "backend": "cuda"}
        assert runs[1] == [[str(server), "--version"]]
        config = ManagedHome(tmp_path).config()
        assert config.managed.llamacpp_binary == str(server)
        assert config.models[0].options["binary"] == str(server)

    def test_a_later_init_keeps_it_and_an_empty_one_clears_it(self, tmp_path, capsys, runs):
        server, home = self._server(tmp_path), str(tmp_path)
        assert cli.main(["init", "--home", home, "--mode", "cpu", "--text",
                         "qwen3-1.7b-q4_k_m", "--llamacpp-binary", str(server)]) == 0
        assert cli.main(["init", "--home", home, "--stt", "whisper-small.en"]) == 0
        config = ManagedHome(tmp_path).config()
        assert config.managed.llamacpp_binary == str(server)
        assert config.managed.text == ModelChoice("qwen3-1.7b-q4_k_m", "cpu")  # kept too
        assert config.models[0].options["binary"] == str(server)
        assert cli.main(["init", "--home", home, "--llamacpp-binary", ""]) == 0
        assert ManagedHome(tmp_path).config().managed.llamacpp_binary == ""
        capsys.readouterr()

    def test_one_that_fails_to_load_is_refused_with_the_loaders_words(self, tmp_path, capsys,
                                                                       runs):
        said, _ = runs
        said.update(code=1, output=b"llama-server: /lib/x86_64-linux-gnu/libc.so.6: version "
                                   b"`GLIBC_2.38' not found (required by libllama.so.1)\n")
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "gpu",
                         "--llamacpp-binary", str(self._server(tmp_path))]) == 1
        out, err = capsys.readouterr()
        line = _error_line(out)
        assert line["code"] == "engine_unusable"
        assert "version `GLIBC_2.38' not found" in line["message"]
        assert "GLIBC_2.38" in err
        assert not (tmp_path / "config.toml").exists()

    def test_one_that_is_missing_is_refused(self, tmp_path, capsys, runs):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu",
                         "--llamacpp-binary", str(tmp_path / "nope")]) == 1
        line = _error_line(capsys.readouterr().out)
        assert line["code"] == "engine_unusable" and "does not exist" in line["message"]
        assert runs[1] == []


def _write_home(home: Path, gateway_port: int, engine_port: int, probe: str = "cpu") -> None:
    """A managed home whose one model is a stand-in llama-server: ``python -m fake_llama``."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(f"""
[server]
host = "127.0.0.1"
port = {gateway_port}

[devices]
probe = "{probe}"
exclusive = true

[[models]]
id = "m"
kind = "text"
engine = "llamacpp"
port = {engine_port}
[models.options]
binary = {json.dumps(sys.executable)}
model = "fake_llama"
""", encoding="utf-8")


#: Stands in for llama-server: `python -m fake_llama ... --port P ...` answers /health on P.
FAKE_LLAMA = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Health).serve_forever()
"""


class TestServe:
    def test_mode_must_be_the_one_the_home_is_set_up_for(self, tmp_path, capsys):
        _write_home(tmp_path, free_port(), free_port())
        assert cli.main(["serve", "--home", str(tmp_path), "--mode", "gpu"]) == 1
        assert "set up for cpu mode, not gpu" in capsys.readouterr().err

    def test_mode_needs_a_home_that_was_set_up(self, tmp_path, capsys):
        assert cli.main(["serve", "--home", str(tmp_path), "--mode", "cpu"]) == 1
        assert "omnia-infer init" in capsys.readouterr().err

    def test_a_port_in_use_is_exit_code_3_and_starts_nothing(self, tmp_path, capsys):
        with socket.socket() as squatter:
            squatter.bind(("127.0.0.1", 0))
            squatter.listen()
            port = squatter.getsockname()[1]
            _write_home(tmp_path, port, free_port())
            assert cli.main(["serve", "--home", str(tmp_path), "--mode", "cpu"]) == 3
        assert f"port {port} on 127.0.0.1 is in use" in capsys.readouterr().err

    def test_the_end_of_stdin_stops_the_gateway_and_its_models(self, tmp_path, monkeypatch):
        """How a parent that dies without a word (Anki killed from a task manager) ends it: the
        pipe closes with the parent, and the gateway stops its models before it exits."""
        home, gateway_port, engine_port = tmp_path / "home", free_port(), free_port()
        _write_home(home, gateway_port, engine_port)
        (tmp_path / "fake_llama.py").write_text(FAKE_LLAMA, encoding="utf-8")
        assert _adopt(home, monkeypatch, TOKEN, "--stdin") == 0
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), os.environ.get("PYTHONPATH", "")])}
        with open(tmp_path / "gateway.log", "wb") as log:
            gateway = subprocess.Popen(
                [sys.executable, "-m", "omnia_infer", "serve", "--home", str(home), "--mode", "cpu",
                 "--exit-with-stdin"], stdin=subprocess.PIPE, stdout=log, stderr=log, env=env)
        try:
            base, auth = (f"http://127.0.0.1:{gateway_port}",
                          {"Authorization": f"Bearer {TOKEN}"})
            _until(lambda: _answers(f"{base}/health"), gateway, tmp_path)
            assert httpx.post(f"{base}/warm", json={"kinds": ["text"]}, headers=auth,
                              timeout=5).status_code == 202
            _until(lambda: _ready(f"{base}/status", auth), gateway, tmp_path)
            assert _answers(f"http://127.0.0.1:{engine_port}/health")

            gateway.stdin.close()
            assert gateway.wait(timeout=60) == 0
        finally:
            if gateway.poll() is None:
                gateway.kill()
                gateway.wait()
        assert not _answers(f"http://127.0.0.1:{engine_port}/health")
        assert "Application shutdown complete" in (tmp_path / "gateway.log").read_text("utf-8")


def _answers(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def _ready(url: str, auth: dict) -> bool:
    state = httpx.get(url, headers=auth, timeout=5).json()["models"]["m"]
    return state["running"] and not state["starting"]


def _until(condition, gateway, tmp_path, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        logs = [tmp_path / "gateway.log", *(tmp_path / "home" / "state" / "logs").glob("*.log")]
        said = "\n".join(p.read_text("utf-8", errors="replace")[-3000:] for p in logs)
        assert gateway.poll() is None, said
        assert time.monotonic() < deadline, said
        time.sleep(0.2)


def _error_line(out: str) -> dict:
    return json.loads(out.strip().splitlines()[-1])


class TestEveryFailureSaysWhy:
    """A program running the CLI (Omnia) reads the JSON line; a person reads stderr."""

    def test_a_full_disk_is_named_with_both_sizes(self, tmp_path, capsys, monkeypatch):
        from omnia_infer.managed import DiskFull

        class Full:
            def model(self, model_id, progress):
                raise DiskFull(2_600_000_000, 1_100_000_000)

        monkeypatch.setattr(Installer, "here", lambda home: Full())
        assert cli.main(["models", "fetch", "whisper-small.en", "--home", str(tmp_path)]) == 1
        out, err = capsys.readouterr()
        assert _error_line(out) == {"event": "error", "code": "disk_full",
                                    "message": "not enough disk space: need 2.6 GB, have 1.1 GB"}
        assert "not enough disk space" in err

    def test_a_usage_mistake_is_a_json_line_and_exit_code_2(self, capsys):
        with pytest.raises(SystemExit) as done:
            cli.main(["init", "--mode", "fast"])
        assert done.value.code == 2
        assert _error_line(capsys.readouterr().out)["code"] == "usage"

    def test_a_refused_init_is_a_json_line(self, tmp_path, capsys):
        assert cli.main(["init", "--home", str(tmp_path), "--mode", "cpu", "--text",
                         "nope"]) == 1
        out, err = capsys.readouterr()
        line = _error_line(out)
        assert line["code"] == "config" and "no pinned model 'nope'" in line["message"]
        assert "no pinned model 'nope'" in err

    def test_an_unknown_model_to_fetch_is_a_json_line(self, tmp_path, capsys):
        assert cli.main(["models", "fetch", "nope", "--home", str(tmp_path)]) == 1
        line = _error_line(capsys.readouterr().out)
        assert line["code"] == "unknown_model" and line["message"].startswith("no pinned model")

    def test_a_refused_token_is_a_json_line(self, tmp_path, monkeypatch, capsys):
        assert _adopt(tmp_path, monkeypatch, "short", "--stdin") == 1
        assert _error_line(capsys.readouterr().out)["code"] == "token"

    def test_a_port_in_use_is_a_json_line(self, tmp_path, capsys):
        with socket.socket() as squatter:
            squatter.bind(("127.0.0.1", 0))
            squatter.listen()
            _write_home(tmp_path, squatter.getsockname()[1], free_port())
            assert cli.main(["serve", "--home", str(tmp_path)]) == 3
        assert _error_line(capsys.readouterr().out)["code"] == "port_in_use"
