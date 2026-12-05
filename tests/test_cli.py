import json
import signal
import subprocess
import sys
import time

import httpx
import pytest

from omnia_infer import cli, config
from tests.helpers import free_port, posix_only


def test_an_admin_token_is_issued_and_listed_with_its_scope(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
    assert cli.main(["token", "issue", "owner", "--admin", "--home", str(tmp_path)]) == 0
    assert "admin token" in capsys.readouterr().err
    assert cli.main(["token", "issue", "friend", "--home", str(tmp_path)]) == 0
    capsys.readouterr()
    assert cli.main(["token", "list", "--home", str(tmp_path)]) == 0
    listed = capsys.readouterr().out
    assert "[admin]" in listed and "[use only]" in listed


def test_tokens_need_no_config_while_state_is_where_it_always_is(tmp_path, monkeypatch, capsys):
    """Every shipped config leaves state/ at its default, so asking for one is only friction."""
    monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)

    assert cli.main(["token", "issue", "laptop", "--home", str(tmp_path)]) == 0
    token = capsys.readouterr().out.strip()
    assert cli.main(["token", "list", "--home", str(tmp_path)]) == 0
    assert "laptop" in capsys.readouterr().out
    assert token and (tmp_path / "state" / "tokens.json").is_file()


class TestTheHome:
    def test_the_home_can_come_from_the_environment(self, tmp_path, monkeypatch, capsys):
        """How a service names it: no flag to forget in every command it runs."""
        monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path))
        assert cli.main(["token", "issue", "laptop"]) == 0
        assert (tmp_path / "state" / "tokens.json").is_file()

    def test_a_relative_config_and_its_paths_resolve_against_the_home(self, tmp_path,
                                                                      monkeypatch, capsys):
        monkeypatch.chdir(tmp_path.parent)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "m.toml").write_text(
            _models_config(tmp_path, model="m.gguf").read_text(encoding="utf-8")
            + '\n[paths]\nstate = "kept"\n', encoding="utf-8")
        assert cli.main(["models", "-c", "configs/m.toml", "--home", str(tmp_path)]) == 0
        loaded = cli._config("configs/m.toml", tmp_path)
        assert loaded.paths.state == tmp_path / "kept"
        assert loaded.paths.model_cache == tmp_path / ".model-cache"

    def test_the_0_3_home_variable_is_still_read(self, tmp_path, monkeypatch):
        """A unit file written for omnia-llm 0.3 names OMNIA_LLM_HOME; it keeps its home."""
        monkeypatch.delenv(config.HOME_ENV, raising=False)
        monkeypatch.setenv(config.LEGACY_HOME_ENV, str(tmp_path))
        assert config.resolve_home() == tmp_path.resolve()
        monkeypatch.setenv(config.HOME_ENV, str(tmp_path / "new"))
        assert config.resolve_home() == (tmp_path / "new").resolve()

    def test_the_0_3_config_variable_is_still_read(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
        monkeypatch.setenv("OMNIA_LLM_CONFIG", str(_models_config(tmp_path, model="m.gguf")))
        assert cli._config(None, tmp_path).models[0].id

    def test_an_installed_package_keeps_the_0_3_home_while_only_it_exists(self, tmp_path,
                                                                          monkeypatch, capsys):
        for name in (config.HOME_ENV, config.LEGACY_HOME_ENV):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(config, "ROOT", tmp_path / "site-packages")
        monkeypatch.setattr(config, "INSTALLED_HOME", tmp_path / ".omnia-infer")
        monkeypatch.setattr(config, "LEGACY_INSTALLED_HOME", tmp_path / ".omnia-llm")
        assert config.resolve_home() == tmp_path / ".omnia-infer"
        (tmp_path / ".omnia-llm").mkdir()
        assert config.resolve_home() == tmp_path / ".omnia-llm"
        assert "0.3 home" in capsys.readouterr().err
        (tmp_path / ".omnia-infer").mkdir()
        assert config.resolve_home() == tmp_path / ".omnia-infer"

    def test_no_config_lists_the_homes_own(self, tmp_path, monkeypatch, capsys):
        monkeypatch.delenv("OMNIA_INFER_CONFIG", raising=False)
        assert cli.main(["models", "--home", str(tmp_path)]) == 1
        assert "available: none" in capsys.readouterr().err


def test_python_m_omnia_llm_still_runs_the_cli():
    """0.3's module name, kept for one release so a deployed unit file keeps working."""
    done = subprocess.run([sys.executable, "-m", "omnia_llm", "--help"], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0 and "omnia-infer" in done.stdout


class TestHangingUp:
    def test_a_platform_without_sighup_still_serves(self, tmp_path, monkeypatch):
        """Windows has no SIGHUP: looked up unguarded, `serve` died before it started."""
        import uvicorn

        ran = []
        monkeypatch.delattr(signal, "SIGHUP", raising=False)
        monkeypatch.setattr(uvicorn.Server, "run", lambda server: ran.append(server))
        monkeypatch.setattr("omnia_infer.server.app.create_app", lambda config: object())
        path = _models_config(tmp_path, model="m.gguf")
        assert cli.main(["serve", "-c", str(path), "--home", str(tmp_path),
                         "--port", str(free_port())]) == 0
        assert ran

    @posix_only
    def test_the_hangup_handler_is_put_back_after_serving(self, tmp_path, monkeypatch):
        import uvicorn

        before = signal.getsignal(signal.SIGHUP)
        during = []
        monkeypatch.setattr(uvicorn.Server, "run",
                            lambda server: during.append(signal.getsignal(signal.SIGHUP)))
        monkeypatch.setattr("omnia_infer.server.app.create_app", lambda config: object())
        assert cli.main(["serve", "-c", str(_models_config(tmp_path, model="m.gguf")),
                         "--port", str(free_port())]) == 0
        assert during and during[0] != before
        assert signal.getsignal(signal.SIGHUP) == before


def _models_config(tmp_path, engine="llamacpp", **options):
    path = tmp_path / "models.toml"
    table = "\n".join(f"{key} = {value!r}" for key, value in options.items())
    path.write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "m"
kind = "text"
engine = "{engine}"
port = 8742
[models.options]
{table}
""", encoding="utf-8")
    return path


def test_models_names_an_option_serve_would_refuse(tmp_path, capsys):
    """Passed here and refused by `serve`, a typo is a service in a restart loop."""
    config_file = _models_config(tmp_path, model="m.gguf", ctx_sise=4096)
    assert cli.main(["models", "-c", str(config_file)]) == 1
    assert "ctx_sise" in capsys.readouterr().err


def test_models_counts_a_model_this_machine_cannot_run_as_a_mistake(tmp_path, capsys):
    """`serve` refuses it on this machine: the same restart loop as a typo."""
    config_file = _models_config(tmp_path, engine="vllm", model="x")
    assert cli.main(["models", "-c", str(config_file)]) == 1
    captured = capsys.readouterr()
    assert "[NOT on cpu]" in captured.out and "runs on nvidia, rocm" in captured.err


def test_models_passes_a_config_serve_would_run(tmp_path, capsys):
    assert cli.main(["models", "-c", str(_models_config(tmp_path, model="m.gguf"))]) == 0
    assert "[ok]" in capsys.readouterr().out


def _gateway_config(tmp_path, port):
    path = tmp_path / "gateway.toml"
    path.write_text(f"""
[server]
port = {port}

[paths]
state = "{(tmp_path / 'state').as_posix()}"
model_cache = "{(tmp_path / 'model-cache').as_posix()}"

[devices]
probe = "cpu"

[[models]]
id = "m"
kind = "text"
engine = "llamacpp"
port = {port + 1 if port < 65535 else port - 1}
[models.options]
model = "m.gguf"
""", encoding="utf-8")
    return path


def _wait_for_health(gateway, port):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        assert gateway.poll() is None, gateway.stdout.read()
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise AssertionError("the gateway never answered /health")


@posix_only
def test_closing_the_terminal_shuts_the_gateway_down_gracefully(tmp_path):
    """The terminal's SIGHUP used to kill it on the spot, without the lifespan shutdown: the
    models, each in a session of its own, went on holding their devices."""
    port = free_port()
    gateway = subprocess.Popen(
        [sys.executable, "-m", "omnia_infer", "serve", "-c", str(_gateway_config(tmp_path, port))],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for_health(gateway, port)
        gateway.send_signal(signal.SIGHUP)
        output, _ = gateway.communicate(timeout=30)
    finally:
        if gateway.poll() is None:
            gateway.kill()
            gateway.wait()
    assert "Application shutdown complete" in output
    assert gateway.returncode == 0


class TestCapabilities:
    @pytest.fixture
    def report(self, monkeypatch):
        from omnia_infer.managed import Capabilities

        answer = {"version": "x", "os": "windows", "arch": "x86_64", "current_mode": "",
                  "modes": {"cpu": {"supported": True, "backend": "cpu", "engine_ready": False,
                                    "reason_code": "", "reason": ""},
                            "gpu": {"supported": False, "backend": "", "engine_ready": False,
                                    "reason_code": "no_gpu", "reason": "No GPU was found."}},
                  "recommended_models": {"cpu": [{"id": "small", "size_mb": 1, "recommended":
                                                  True}], "gpu": []},
                  "kinds": ["text", "stt"],
                  "models": {"text": {"cpu": [{"id": "small", "size_mb": 1, "default": True,
                                               "runs_on": "cpu"}], "gpu": []},
                             "stt": {"cpu": [{"id": "whisper-small.en", "size_mb": 484,
                                              "default": True, "runs_on": "cpu"}],
                                     "gpu": []}},
                  "engines": {"faster_whisper": {"installed": False}}}
        modes = []

        class Fake:
            def report(self, *, current_mode):
                modes.append(current_mode)
                return answer

        monkeypatch.setattr(Capabilities, "here", classmethod(lambda cls, home=None: Fake()))
        return answer, modes

    def test_json_is_the_whole_report_and_works_without_a_server(self, tmp_path, capsys, report):
        answer, modes = report
        assert cli.main(["capabilities", "--json", "--home", str(tmp_path)]) == 0
        assert json.loads(capsys.readouterr().out) == answer and modes == [""]

    def test_without_json_it_says_why_a_mode_is_not_supported(self, tmp_path, capsys, report):
        assert cli.main(["capabilities", "--home", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "gpu  not supported: No GPU was found. [no_gpu]" in out
        assert "text model: small (1 MB)" in out
        assert "stt model: whisper-small.en (484 MB)" in out
        assert "speech recognition: not installed" in out
