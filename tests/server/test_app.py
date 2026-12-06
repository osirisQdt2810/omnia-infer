"""The HTTP gateway: what is open, what needs a token, the lockout, and the /v1 paths."""

import asyncio
import json
import socket
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from omnia_infer.config import (
    AppConfig,
    DevicesConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)
from omnia_infer.server.access.lockout import MAX_FAILURES
from omnia_infer.server.app import create_app
from tests.helpers import fake_lifecycle, fake_probe, gpu, until

TEXT = ModelSpec("omnia-local", "text", "vllm", 8722, options={"model": "t"})
IMAGE = ModelSpec("sdxl-turbo", "image", "diffusers", 8723, options={"model": "i"})


@pytest.fixture
def client(tmp_path):
    cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                    (TEXT,))
    app = create_app(cfg, fake_probe([gpu(7)]))
    token = app.state.tokens.issue("tester")
    return TestClient(app), token


class _Gateway:
    """A text and an image model whose engines only record: every start, every request."""

    def __init__(self, tmp_path, models=(TEXT, IMAGE)):
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                        tuple(models))
        self.app = create_app(cfg, fake_probe([gpu(7)]))
        self.token = self.app.state.tokens.issue("tester")
        self.http = TestClient(self.app)
        self.started: list[str] = []
        self.forwarded: list[httpx.Request] = []
        for engine in self.app.state.gateway.manager.engines.values():
            engine.ensure_running = self._start(engine.id)
            self.answer(engine.id, lambda request: httpx.Response(200, json={"ok": True}))

    def _start(self, model_id):
        async def ensure_running(prefer=(), **start):
            self.started.append(model_id)
        return ensure_running

    def answer(self, model_id, respond):
        """What the engine serving ``model_id`` answers, in place of a real one."""
        def upstream(request):
            self.forwarded.append(request)
            return respond(request)
        engine = self.app.state.gateway.manager.engines[model_id]
        engine._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))

    def request(self, method, path, **kwargs):
        headers = {"Authorization": f"Bearer {self.token}", **kwargs.pop("headers", {})}
        return self.http.request(method, path, headers=headers, **kwargs)


@pytest.fixture
def gateway(tmp_path):
    return _Gateway(tmp_path)


def test_health_needs_no_token(client):
    c, _ = client
    assert c.get("/health").json() == {"ok": True}


@pytest.mark.parametrize("route", ["/status", "/v1/models"])
def test_everything_else_needs_one(client, route):
    c, token = client
    assert c.get(route).status_code == 401
    assert c.get(route, headers={"Authorization": f"Bearer {token}"}).status_code == 200


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
@pytest.mark.parametrize("path", ["/status", "/capabilities", "/warm", "/stop", "/v1/models",
                                  "/v1/chat/completions", "/v1/images/generations",
                                  "/openapi.json", "/docs"])
def test_no_path_but_health_answers_without_a_token(gateway, path, method):
    """Refused before routing, whatever the method: a route cannot forget the check, and a
    caller without a token learns nothing, not even which methods a path takes."""
    r = gateway.http.request(method, path, content=b'{"model": "omnia-local"}')
    assert r.status_code == 401
    assert gateway.started == [] and gateway.forwarded == []


def test_the_model_listing_has_kinds(client):
    c, token = client
    data = c.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).json()["data"]
    assert data == [{"id": "omnia-local", "object": "model", "owned_by": "omnia-infer",
                     "kind": "text"}]


def test_no_image_model_is_an_honest_501(client):
    c, token = client
    r = c.post("/v1/images/generations", json={"prompt": "x"},
               headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 501


@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
def test_the_clients_token_never_reaches_the_engine(gateway, header):
    """Our token is ours: the engine is not asked to verify it and must not see it."""
    value = f"Bearer {gateway.token}" if header == "Authorization" else gateway.token
    r = gateway.http.post("/v1/chat/completions", json={"model": "omnia-local"},
                          headers={header: value, "X-Trace": "kept"})
    assert r.status_code == 200
    sent = gateway.forwarded[0].headers
    assert "authorization" not in sent and "x-api-key" not in sent and sent["x-trace"] == "kept"


@pytest.mark.parametrize("path", ["/v1/models", "/v1//models", "/v1/models/", "/v1//models//"])
def test_the_listing_answers_from_config_however_it_is_slashed(gateway, path):
    """Omnia asks for ``<base>/models``; a Base URL typed with a trailing slash makes that
    ``//models``, which must list rather than cold-start a model to be told 404."""
    r = gateway.request("GET", path)
    assert r.status_code == 200
    assert [m["id"] for m in r.json()["data"]] == ["omnia-local", "sdxl-turbo"]
    assert gateway.started == [] and gateway.forwarded == []


def test_one_model_is_described_from_config(gateway):
    r = gateway.request("GET", "/v1/models/sdxl-turbo")
    assert r.json() == {"id": "sdxl-turbo", "object": "model", "owned_by": "omnia-infer",
                        "kind": "image"}
    assert gateway.started == []


def test_an_unknown_model_is_a_404_not_a_cold_start(gateway):
    r = gateway.request("GET", "/v1/models/nothing-here")
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found"
    assert gateway.started == [] and gateway.forwarded == []


@pytest.mark.parametrize("method, path", [
    ("GET", "/v1/"), ("GET", "/v1//"), ("POST", "/v1/"),
    ("GET", "/v1/images"), ("GET", "/v1/images/edits"), ("POST", "/v1/images/edits"),
    ("POST", "/v1/images/variations"), ("POST", "/v1/images/generations/extra"),
])
def test_a_path_nothing_here_serves_is_a_404_not_a_cold_start(gateway, method, path):
    """Sent on, the text model would answer these with a 404 of its own, after a cold start."""
    r = gateway.request(method, path, json={"prompt": "a lighthouse"})
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found"
    assert gateway.started == [] and gateway.forwarded == []


@pytest.mark.parametrize("path", ["/v1/%2e%2e/metrics", "/v1/models/..%2fmetrics",
                                  "/v1/chat/%2e/completions"])
def test_a_path_with_dot_segments_is_refused_not_forwarded(gateway, path):
    """Resolved on the way out, ``/v1/../metrics`` is the engine's own ``/metrics``."""
    r = gateway.request("GET", path)
    assert r.status_code == 400
    assert gateway.started == [] and gateway.forwarded == []


@pytest.mark.parametrize("path, model, upstream", [
    ("/v1//chat//completions", "omnia-local", "/v1/chat/completions"),
    ("/v1//images/generations/", "sdxl-turbo", "/v1/images/generations"),
])
def test_repeated_slashes_collapse_before_a_request_is_routed(gateway, path, model, upstream):
    r = gateway.request("POST", path, json={"prompt": "a lighthouse"})
    assert r.status_code == 200
    assert gateway.started == [model] and gateway.forwarded[0].url.path == upstream


@pytest.mark.parametrize("path, kind, served", [
    ("/v1/chat/completions", "text", "omnia-local"),
    ("/v1/images/generations", "image", "sdxl-turbo"),
])
def test_a_model_not_served_is_a_404_for_every_kind(gateway, path, kind, served):
    """The text and image routes refuse an unserved model as speech does; nothing starts."""
    r = gateway.request("POST", path, json={"model": "gemma-4-26b-a4b-it"})
    assert r.status_code == 404 and gateway.started == []
    error = r.json()["error"]
    assert error["type"] == "model_not_served"
    assert error["message"].startswith(
        f"this server does not serve 'gemma-4-26b-a4b-it' as a {kind} model; "
        f"it serves {served!r}.")


def test_an_engine_that_does_not_answer_is_not_called_a_failed_start(gateway):
    """httpx's timeouts carry no message; the type is then the only clue there is."""
    def times_out(request):
        raise httpx.ReadTimeout("")
    gateway.answer("omnia-local", times_out)
    r = gateway.request("POST", "/v1/chat/completions", json={})
    assert r.status_code == 502
    assert r.json()["error"]["message"] == "the local engine did not answer: ReadTimeout"


def test_a_start_that_fails_is_reported_as_one(gateway):
    async def fails(prefer=(), **start):
        raise RuntimeError("")
    gateway.app.state.gateway.manager.engines["omnia-local"].ensure_running = fails
    r = gateway.request("POST", "/v1/chat/completions", json={})
    assert r.status_code == 502
    assert r.json()["error"]["message"] == "local engine failed to start: RuntimeError"


def test_a_port_in_use_is_a_502_that_says_so_and_holds_no_device(tmp_path):
    with socket.socket() as squatter:
        squatter.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        squatter.bind(("127.0.0.1", 0))
        squatter.listen()
        port = squatter.getsockname()[1]
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                        (ModelSpec("omnia-local", "text", "vllm", port, options={"model": "t"}),))
        app = create_app(cfg, fake_probe([gpu(7)]))
        engine = app.state.gateway.manager.engines["omnia-local"]
        engine.command = lambda device: [sys.executable, "-c", "import time; time.sleep(60)"]
        engine.startup_timeout_seconds = 1
        token = app.state.tokens.issue("tester")
        r = TestClient(app).post("/v1/chat/completions", json={},
                                 headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 502
    assert f"port {port} is in use (a leftover engine?)" in r.json()["error"]["message"]
    assert app.state.gateway.manager.status()["omnia-local"]["device"] is None


def _config_file(tmp_path):
    path = tmp_path / "gateway.toml"
    path.write_text(f"""
[paths]
state = "{(tmp_path / 'state').as_posix()}"
model_cache = "{(tmp_path / 'model-cache').as_posix()}"

[[models]]
id = "omnia-local"
kind = "text"
engine = "vllm"
port = 8722
[models.options]
model = "t"
""", encoding="utf-8")
    return path


def _restart(config_file):
    return TestClient(create_app(AppConfig.load(config_file), fake_probe([gpu(7)])))


def test_a_new_install_accepts_no_token_it_did_not_issue(tmp_path):
    """No key is generated behind the operator's back: the only way in is `token issue`."""
    c = _restart(_config_file(tmp_path))
    assert not (tmp_path / "state" / "api-key.txt").exists()
    assert c.app.state.tokens.names() == []


def test_the_first_versions_key_keeps_working(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "api-key.txt").write_text("omnia-oldkey\n")
    c = _restart(_config_file(tmp_path))
    assert c.get("/status", headers={"Authorization": "Bearer omnia-oldkey"}).status_code == 200


def test_revoking_the_first_versions_key_survives_a_restart(tmp_path):
    """The gateway adopts the old key file at every start, so revoking has to retire the file,
    or the next restart would quietly let the key back in."""
    from omnia_infer import cli

    config_file = _config_file(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "api-key.txt").write_text("omnia-oldkey\n")
    _restart(config_file)  # adopted as "legacy"

    assert cli.main(["token", "revoke", "legacy", "-c", str(config_file)]) == 0
    after = _restart(config_file)
    assert after.get("/status", headers={"Authorization": "Bearer omnia-oldkey"}).status_code == 401


def test_a_guesser_is_locked_out_even_when_spoofing_forwarded_for(client):
    """ngrok forwards the client's X-Forwarded-For untouched and adds its own as a SECOND
    header; keying on the first would let each guess pretend to be someone new."""
    c, token = client
    codes = [c.get("/status", headers=[("Authorization", "Bearer wrong"),
                                       ("X-Forwarded-For", f"10.0.0.{i}"),
                                       ("X-Forwarded-For", "58.0.0.1")]).status_code
             for i in range(MAX_FAILURES + 1)]
    assert codes[-1] == 429 and set(codes[:MAX_FAILURES]) == {401}
    blocked = c.get("/status", headers=[("Authorization", f"Bearer {token}"),
                                        ("X-Forwarded-For", "58.0.0.1")])
    assert blocked.status_code == 429


def test_requests_without_a_token_never_clear_a_guessers_count(client):
    """Judged by status codes, a path answering below 400 without a token (FastAPI's docs, the
    307 for "/health/") counted as a success, so interleaving one made guessing free."""
    c, _ = client
    wrong = {"Authorization": "Bearer wrong"}
    for _ in range(MAX_FAILURES):
        c.get("/status", headers=wrong)
        c.get("/openapi.json")
        c.get("/health/", follow_redirects=False)
    assert c.get("/status", headers=wrong).status_code == 429


def test_health_never_clears_a_guessers_count(client):
    """Open, so no success either: interleaved with the guesses, it must not reset them."""
    c, _ = client
    wrong = {"Authorization": "Bearer wrong"}
    for _ in range(MAX_FAILURES):
        c.get("/status", headers=wrong)
        c.get("/health")
    assert c.get("/status", headers=wrong).status_code == 429


def test_health_counts_for_nothing_in_the_lockout(client):
    """Open, so neither a failure nor a success, whatever token it carries."""
    c, token = client
    for _ in range(MAX_FAILURES * 2):
        c.get("/health", headers={"Authorization": "Bearer wrong"})
    assert c.get("/status", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_another_client_is_not_locked_out_by_one_guesser(client):
    c, token = client
    for _ in range(MAX_FAILURES):
        c.get("/status", headers=[("Authorization", "Bearer wrong"), ("X-Forwarded-For", "1.1.1.1")])
    ok = c.get("/status", headers=[("Authorization", f"Bearer {token}"),
                                   ("X-Forwarded-For", "2.2.2.2")])
    assert ok.status_code == 200


def test_a_gateway_going_away_gives_its_devices_back(tmp_path):
    cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                    (TEXT,))
    app = create_app(cfg, fake_probe([gpu(7)]))
    stopped = []

    async def stop(reason):
        stopped.append(reason)

    app.state.gateway.manager.engines["omnia-local"].stop = stop
    with TestClient(app):
        assert app.state.gateway.manager._reaper is not None and not app.state.gateway.manager._reaper.done()
    assert stopped == ["gateway shutting down"]


@pytest.mark.parametrize("kinds", [5, "text", [1, 2], {"text": True}])
def test_warm_refuses_kinds_of_the_wrong_shape(client, kinds):
    """A bare number was a 500, and a string warmed whatever it happened to contain."""
    c, token = client

    r = c.post("/warm", json={"kinds": kinds}, headers={"Authorization": f"Bearer {token}"})

    assert r.status_code == 400
    assert r.json()["error"]["type"] == "bad_request"



def _settings_gateway(tmp_path, minutes=30, client="tester"):
    cfg = AppConfig(ServerConfig(idle_timeout_minutes=minutes),
                    PathsConfig(state=tmp_path / "state"), DevicesConfig(), (TEXT,))
    app = create_app(cfg, fake_probe([gpu(7)]))
    token = app.state.tokens.issue(client)
    return TestClient(app), {"Authorization": f"Bearer {token}"}


def test_the_idle_timeout_defaults_to_the_config_value(tmp_path):
    c, auth_header = _settings_gateway(tmp_path, minutes=45)
    r = c.get("/settings", headers=auth_header)
    assert r.status_code == 200
    assert r.json() == {"idle_timeout_minutes": 45, "default_idle_timeout_minutes": 45,
                        "device_idle_timeout_minutes": {"cpu": 45, "gpu": 45}}
    assert c.get("/status", headers=auth_header).json()["idle_timeout_minutes"] == 45


def test_a_changed_idle_timeout_is_kept_across_a_restart(tmp_path):
    c, auth_header = _settings_gateway(tmp_path)
    r = c.put("/settings", json={"idle_timeout_minutes": 5.5}, headers=auth_header)
    assert r.status_code == 200
    assert r.json() == {"idle_timeout_minutes": 5.5, "default_idle_timeout_minutes": 30,
                        "device_idle_timeout_minutes": {"cpu": 5.5, "gpu": 5.5}}
    assert c.get("/status", headers=auth_header).json()["idle_timeout_minutes"] == 5.5

    restarted, auth_header = _settings_gateway(tmp_path, client="after-restart")
    assert restarted.get("/settings", headers=auth_header).json()["idle_timeout_minutes"] == 5.5


@pytest.mark.parametrize("body", [{"idle_timeout_minutes": 0}, {"idle_timeout_minutes": 1441},
                                  {"idle_timeout_minutes": True}, {"idle_timeout_minutes": "10"},
                                  {}, {"idle_timeout_minutes": 10, "other": 1}])
def test_a_bad_idle_timeout_is_a_400_that_names_the_range(tmp_path, body):
    c, auth_header = _settings_gateway(tmp_path)
    r = c.put("/settings", json=body, headers=auth_header)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "bad_request"
    assert "between 1 and 1440" in r.json()["error"]["message"]
    assert c.get("/settings", headers=auth_header).json()["idle_timeout_minutes"] == 30


def test_a_body_that_is_not_json_is_a_400(tmp_path):
    c, auth_header = _settings_gateway(tmp_path)
    r = c.put("/settings", content=b"ten", headers=auth_header)
    assert r.status_code == 400 and r.json()["error"]["type"] == "bad_request"


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_the_settings_need_a_token(tmp_path, method):
    c, _ = _settings_gateway(tmp_path)
    r = c.request(method, "/settings", json={"idle_timeout_minutes": 5})
    assert r.status_code == 401
    assert not (tmp_path / "state" / "settings.json").exists()


class TestCapabilities:
    """What this machine can run as a managed install, for a client choosing CPU or GPU."""

    @pytest.fixture
    def reports(self, monkeypatch):
        """Records the home and the mode each report was asked for, and answers a stand-in."""
        from omnia_infer.managed import Capabilities

        asked = []

        class Report:
            def __init__(self, home):
                self.home = home

            def report(self, *, current_mode, admin=None, mode_error=None, served=None,
                       on_gpu=None):
                asked.append((self.home.root, current_mode))
                return {"current_mode": current_mode, "modes": {}, "admin": admin,
                        "mode_error": mode_error}

        monkeypatch.setattr(Capabilities, "here",
                            classmethod(lambda cls, home=None: Report(home)))
        return asked

    def test_it_needs_a_token(self, client, reports):
        c, _ = client
        assert c.get("/capabilities").status_code == 401
        assert reports == []

    def test_it_reports_the_mode_being_served_for_the_home(self, client, reports):
        c, token = client
        r = c.get("/capabilities", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200 and r.json()["current_mode"] == "gpu"
        assert reports and reports[0][1] == "gpu"

    def test_control_is_answered_for_the_token_asking(self, tmp_path, reports):
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                        (TEXT,))
        app = create_app(cfg, fake_probe([gpu(7)]))
        plain, admin = app.state.tokens.issue("friend"), app.state.tokens.issue("owner",
                                                                                admin=True)
        c = TestClient(app)
        assert c.get("/capabilities",
                     headers={"Authorization": f"Bearer {plain}"}).json()["admin"] is False
        assert c.get("/capabilities",
                     headers={"Authorization": f"Bearer {admin}"}).json()["admin"] is True

    def test_a_cpu_gateway_serves_the_cpu_mode(self, tmp_path, reports):
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"),
                        DevicesConfig(probe="cpu"),
                        (ModelSpec("m", "text", "llamacpp", 8722, options={"model": "m.gguf"}),),
                        home=tmp_path)
        app = create_app(cfg, fake_probe([gpu(0, backend="cpu")], backend="cpu"))
        token = app.state.tokens.issue("tester")
        r = TestClient(app).get("/capabilities", headers={"Authorization": f"Bearer {token}"})
        assert r.json()["current_mode"] == "cpu" and reports == [(tmp_path, "cpu")]


def test_status_shows_a_desktops_own_gpu_as_free(tmp_path):
    """With [devices] exclusive, the display's memory does not make the card look busy in
    /status while models start on it."""
    cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"),
                    DevicesConfig(exclusive=True), (TEXT,))
    app = create_app(cfg, fake_probe([gpu(0, used=900, util=15)]))
    token = app.state.tokens.issue("tester")
    [card] = TestClient(app).get("/status", headers={"Authorization": f"Bearer {token}"}
                                 ).json()["devices"]
    assert card["free"] is True


class TestTheSetupApi:
    """Choosing a managed home's models over HTTP: an admin token's, and only on a managed
    home."""

    @pytest.fixture
    def managed(self, tmp_path):
        from omnia_infer.config import ManagedConfig

        cfg = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="cpu"),
                        (), home=tmp_path, managed=ManagedConfig.of_mode("cpu"))
        app = create_app(cfg, fake_probe([gpu(0, backend="cpu")], backend="cpu"))
        tokens = app.state.tokens
        return (TestClient(app), {"Authorization": f"Bearer {tokens.issue('owner', admin=True)}"},
                {"Authorization": f"Bearer {tokens.issue('friend')}"})

    def test_any_token_may_read_it(self, managed):
        c, _admin, plain = managed
        r = c.get("/setup", headers=plain)
        assert r.status_code == 200
        assert r.json() == {"selection": {"mode": "cpu", "text": "", "stt": [],
                                          "choices": {"text": None, "stt": []}, "on_gpu": []},
                            "job": {"id": "", "state": "idle", "request": {}, "step": "",
                                    "name": "", "done": 0, "total": 0, "percent": -1,
                                    "error": "", "error_code": ""}}

    @pytest.mark.parametrize("method, path", [("PUT", "/setup"), ("DELETE", "/setup/job")])
    def test_a_token_that_is_not_admin_is_a_403_the_lockout_does_not_count(self, managed,
                                                                          method, path):
        c, _admin, plain = managed
        for _ in range(MAX_FAILURES + 2):
            r = c.request(method, path, json={"text": "qwen3-1.7b-q4_k_m"}, headers=plain)
            assert r.status_code == 403 and r.json()["error"]["type"] == "forbidden"
        assert c.get("/status", headers=plain).status_code == 200

    def test_a_wrong_token_is_still_a_401_the_lockout_counts(self, managed):
        c, _admin, _plain = managed
        codes = [c.put("/setup", json={}, headers={"Authorization": "Bearer wrong"}).status_code
                 for _ in range(MAX_FAILURES + 1)]
        assert set(codes[:MAX_FAILURES]) == {401} and codes[-1] == 429

    def test_a_refusal_carries_its_code(self, managed):
        c, admin, _plain = managed
        r = c.put("/setup", json={"text": "nope"}, headers=admin)
        assert r.status_code == 400 and r.json()["error"]["type"] == "unknown_model"
        r = c.delete("/setup/job", headers=admin)
        assert r.status_code == 409 and r.json()["error"]["type"] == "no_job"

    def test_a_hand_config_is_not_managed(self, client):
        c, _token = client
        app = c.app
        owner = app.state.tokens.issue("owner", admin=True)
        r = c.put("/setup", json={"text": "qwen3-1.7b-q4_k_m"},
                  headers={"Authorization": f"Bearer {owner}"})
        assert r.status_code == 409 and r.json()["error"]["type"] == "not_managed"


def test_no_model_set_up_yet_is_a_501_that_says_how_to_choose_one(tmp_path):
    from omnia_infer.config import ManagedConfig

    cfg = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="cpu"), (),
                    home=tmp_path, managed=ManagedConfig.of_mode("cpu"))
    app = create_app(cfg, fake_probe([gpu(0, backend="cpu")], backend="cpu"))
    token = app.state.tokens.issue("tester")
    r = TestClient(app).post("/v1/chat/completions", json={"model": "x"},
                             headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 501 and r.json()["error"]["type"] == "not_configured"
    assert "no text model is set up on this server yet" in r.json()["error"]["message"]


def test_a_managed_gpu_that_cannot_be_probed_is_served_on_the_cpu(tmp_path, monkeypatch):
    """The HTTP API stays reachable, so a client can switch the home back to CPU mode."""
    import omnia_infer.server.serving.gateway as gateway_module
    from omnia_infer.config import ManagedConfig
    from omnia_infer.devices import DeviceError

    def detect(name):
        if name != "cpu":
            raise DeviceError(f"device probe {name!r} is configured but not available here")
        return fake_probe([gpu(0, backend="cpu")], backend="cpu")

    monkeypatch.setattr(gateway_module, "detect", detect)
    cfg = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="nvidia"),
                    (), home=tmp_path, managed=ManagedConfig.of_mode("gpu"))
    app = create_app(cfg)
    assert app.state.gateway.mode == "cpu"
    assert app.state.gateway.mode_error["reason_code"] == "probe_failed"


STT = ModelSpec("whisper-small.en", "stt", "faster_whisper", 8725,
                options={"model": "/models/whisper-small.en"})


class TestSpeechRecognition:
    """``/v1/audio/transcriptions``: multipart, routed by its form's ``model`` to a speech
    model, and nothing else under /v1/audio."""

    @pytest.fixture
    def speech(self, tmp_path):
        gateway = _Gateway(tmp_path, models=(TEXT, STT))
        gateway.answer(STT.id, lambda request: httpx.Response(200, json={"text": "B."}))
        return gateway

    def _transcribe(self, gateway, path="/v1/audio/transcriptions", **data):
        return gateway.request("POST", path, data={"model": STT.id, **data},
                               files={"file": ("a.wav", b"RIFF-audio", "audio/wav")})

    def test_a_transcription_reaches_the_speech_model_it_names(self, speech):
        r = self._transcribe(speech, response_format="verbose_json")
        assert r.status_code == 200 and r.json() == {"text": "B."}
        assert speech.started == ["whisper-small.en"]
        sent = speech.forwarded[0]
        assert sent.url.path == "/v1/audio/transcriptions"
        # Forwarded as it came: the multipart body untouched, its boundary kept.
        assert sent.headers["content-type"].startswith("multipart/form-data; boundary=")
        assert b"RIFF-audio" in sent.content and b"verbose_json" in sent.content

    @pytest.mark.parametrize("model", ["whisper-large-v3-turbo", "whisper-1", "omnia-local"])
    def test_a_model_not_served_is_a_404_not_another_model(self, speech, model):
        """A learner picked a speech model the server does not serve: refused, naming the one
        it serves, instead of answered by that one under the picked name."""
        r = self._transcribe(speech, model=model)
        assert r.status_code == 404 and speech.started == []
        error = r.json()["error"]
        assert error["type"] == "model_not_served"
        assert f"does not serve {model!r} as a stt model" in error["message"]
        assert "it serves 'whisper-small.en'" in error["message"]

    def test_a_form_naming_no_model_reaches_the_speech_model(self, speech):
        r = speech.request("POST", "/v1/audio/transcriptions",
                           files={"file": ("a.wav", b"RIFF-audio", "audio/wav")})
        assert r.status_code == 200 and speech.started == ["whisper-small.en"]

    def test_the_form_model_picks_the_exact_one(self, tmp_path):
        other = ModelSpec("whisper-large-v3", "stt", "faster_whisper", 8726,
                          options={"model": "/models/large"})
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                        (STT, other))
        app = create_app(cfg, fake_probe([gpu(7)]))
        manager = app.state.gateway.manager
        from omnia_infer.server.routes.v1 import RequestedModel

        content_type, body = _form(model="whisper-large-v3")
        assert manager.route("stt", RequestedModel.of(body, content_type)).id == "whisper-large-v3"

    @pytest.mark.parametrize("path", ["/v1/audio/translations", "/v1/audio/speech",
                                      "/v1/audio"])
    def test_anything_else_under_audio_is_a_404_not_a_cold_start(self, speech, path):
        r = self._transcribe(speech, path=path)
        assert r.status_code == 404 and speech.started == []

    def test_no_speech_model_is_a_501(self, gateway):
        r = gateway.request("POST", "/v1/audio/transcriptions", data={"model": "whisper-1"},
                            files={"file": ("a.wav", b"x", "audio/wav")})
        assert r.status_code == 501
        assert "no stt model is set up on this server yet" in r.json()["error"]["message"]

    def test_a_body_over_the_cap_is_a_413_before_a_model_starts(self, speech, monkeypatch):
        from omnia_infer.forms import capped_body

        monkeypatch.setattr(capped_body, "MAX_BODY_BYTES", 50)
        r = self._transcribe(speech)
        assert r.status_code == 413 and speech.started == []


def _form(**data):
    request = httpx.Request("POST", "http://x/", data=data,
                            files={"file": ("a.wav", b"x", "audio/wav")})
    return request.headers["content-type"], request.read()


class _GatedStream(httpx.AsyncByteStream):
    """An engine's SSE body that sends each chunk only when the test releases it."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.release = [asyncio.Event() for _ in chunks]
        self.closed = False

    async def __aiter__(self):
        for chunk, gate in zip(self.chunks, self.release, strict=True):
            await gate.wait()
            yield chunk

    async def aclose(self):
        self.closed = True


class TestStreaming:
    """A ``stream: true`` chat is passed on as the engine sends it, not after the whole reply
    (0.3 answered such a request with a 200 and an empty body)."""

    CHUNKS = [b'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n',
              b'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n', b"data: [DONE]\n\n"]

    async def _drive(self, gateway, stream, *, disconnect_after=None):
        """Run one streamed request through the ASGI app; the body chunks as they were sent."""
        gateway.answer("omnia-local", lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream))
        sent, done = [], asyncio.Event()
        body = json.dumps({"model": "omnia-local", "stream": True}).encode()
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"authorization", f"Bearer {gateway.token}".encode()),
                             (b"content-type", b"application/json"),
                             (b"content-length", str(len(body)).encode())],
                 "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8721)}
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                sent.append(("start", message["status"]))
            elif message["type"] == "http.response.body" and message.get("body"):
                sent.append(message["body"])
                if disconnect_after is not None and len(sent) - 1 >= disconnect_after:
                    done.set()

        task = asyncio.create_task(gateway.app(scope, receive, send))
        return task, sent, done

    async def test_chunks_arrive_as_the_engine_sends_them(self, gateway):
        stream = _GatedStream(self.CHUNKS)
        task, sent, done = await self._drive(gateway, stream)
        for i, gate in enumerate(stream.release):
            gate.set()
            # This chunk reaches the client before the engine has sent the next one.
            await until(lambda i=i: len(sent) == i + 2, timeout=5)
            assert sent[-1] == self.CHUNKS[i]
        done.set()
        await task
        assert sent[0] == ("start", 200) and b"".join(sent[1:]) == b"".join(self.CHUNKS)
        assert stream.closed

    async def test_a_client_that_goes_away_closes_the_engines_stream(self, gateway):
        stream = _GatedStream(self.CHUNKS)
        task, sent, done = await self._drive(gateway, stream, disconnect_after=1)
        stream.release[0].set()
        await until(lambda: done.is_set(), timeout=5)
        await asyncio.wait_for(task, 5)
        assert stream.closed

    def test_a_non_streamed_reply_is_whole(self, gateway):
        gateway.answer("omnia-local", lambda request: httpx.Response(200, json={"ok": True}))
        r = gateway.request("POST", "/v1/chat/completions", json={"model": "omnia-local"})
        assert r.status_code == 200 and r.json() == {"ok": True}


def test_a_home_set_up_by_0_3_is_managed_and_can_be_set_up(tmp_path):
    """0.3's init wrote no [managed] table; its home is still managed (0.3 said so too)."""
    config_file = tmp_path / "config.toml"
    config_file.write_text(f"""
[devices]
probe = "cpu"

[paths]
state = "{(tmp_path / 'state').as_posix()}"

[[models]]
id = "qwen3-1.7b-q4_k_m"
kind = "text"
engine = "llamacpp"
port = 8742
[models.options]
model = "m.gguf"
""", encoding="utf-8")
    app = create_app(AppConfig.load(config_file, home=tmp_path),
                     fake_probe([gpu(0, backend="cpu")], backend="cpu"))
    assert app.state.gateway.config.managed.text == ModelChoice("qwen3-1.7b-q4_k_m", "cpu")
    owner = app.state.tokens.issue("owner", admin=True)
    r = TestClient(app).get("/setup", headers={"Authorization": f"Bearer {owner}"})
    selection = r.json()["selection"]
    assert (selection["mode"], selection["text"], selection["stt"]) == (
        "cpu", "qwen3-1.7b-q4_k_m", [])


def test_a_hand_config_elsewhere_is_not_mistaken_for_a_0_3_home(tmp_path):
    app = create_app(AppConfig.load(_config_file(tmp_path), home=tmp_path),
                     fake_probe([gpu(7)]))
    assert app.state.gateway.config.managed is None


class TestTheGpuAlone:
    """0.5: a text model on the GPU and a speech model on the CPU, in one gateway: what is on
    the GPU is reported, stopped and timed out apart."""

    @pytest.fixture
    async def mixed(self, tmp_path):
        text = ModelSpec("gemma", "text", "llamacpp", 8722, options={"model": "g.gguf"})
        speech = ModelSpec("whisper", "stt", "faster_whisper", 8725, options={"model": "w"},
                           probe="cpu")
        cfg = AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"), DevicesConfig(),
                        (text, speech))
        app = create_app(cfg, fake_probe([gpu(7)]))
        manager = app.state.gateway.manager
        for engine in manager.engines.values():
            fake_lifecycle(engine)
            await engine.ensure_running()
        headers = {"Authorization": f"Bearer {app.state.tokens.issue('tester')}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway", headers=headers) as client:
            yield client, manager

    async def test_status_says_which_models_are_on_the_gpu(self, mixed):
        client, _manager = mixed
        status = (await client.get("/status")).json()
        assert status["gpu"] == {"models": ["gemma"], "running": ["gemma"],
                                 "idle_timeout_minutes": 30}
        assert (status["models"]["gemma"]["on_gpu"], status["models"]["whisper"]["on_gpu"]) == (
            True, False)
        assert status["models"]["whisper"]["device"] == "cpu:0"
        assert {"nvidia:7", "cpu:0"} <= {d["id"] for d in status["devices"]}

    async def test_stopping_the_gpu_leaves_the_cpu_model_serving(self, mixed):
        client, manager = mixed
        r = await client.post("/stop", json={"device": "gpu"})
        assert r.json() == {"stopped": True, "device": "gpu", "models": ["gemma"]}
        assert manager.engines["whisper"].running and not manager.engines["gemma"].running
        r = await client.post("/stop")  # 0.4's: every model
        assert r.json() == {"stopped": True, "device": "all", "models": ["whisper"]}

    async def test_a_device_that_is_not_one_is_a_400(self, mixed):
        client, manager = mixed
        r = await client.post("/stop", json={"device": "tpu"})
        assert r.status_code == 400 and r.json()["error"]["type"] == "bad_request"
        assert all(engine.running for engine in manager.engines.values())

    async def test_the_gpu_gets_an_idle_timeout_of_its_own(self, mixed):
        client, _manager = mixed
        r = await client.put("/settings", json={"idle_timeout_minutes": 10, "device": "gpu"})
        assert r.json()["device_idle_timeout_minutes"] == {"cpu": 30, "gpu": 10}
        status = (await client.get("/status")).json()
        assert (status["idle_timeout_minutes"], status["gpu"]["idle_timeout_minutes"]) == (30, 10)


def test_a_prompt_longer_than_the_context_is_said_plainly(tmp_path):
    """llama-server's own words were "try increasing it"; Omnia shows this one to the user."""
    qwen = ModelSpec("qwen", "text", "llamacpp", 8722, options={"model": "q.gguf"})
    gw = _Gateway(tmp_path, models=(qwen,))
    gw.answer("qwen", lambda request: httpx.Response(400, json={"error": {
        "code": 400, "message": "the request exceeds the available context size, try "
        "increasing it", "type": "exceed_context_size_error", "n_prompt_tokens": 3012,
        "n_ctx": 2048}}))
    r = gw.request("POST", "/v1/chat/completions", json={"model": "qwen", "messages": []})
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["n_prompt_tokens"], error["n_ctx"]) == (
        "exceed_context_size_error", 3012, 2048)
    assert "3012 tokens long" in error["message"] and "holds 2048 tokens" in error["message"]
    assert "ctx_size" in error["message"]
