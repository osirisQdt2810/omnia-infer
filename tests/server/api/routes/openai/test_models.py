"""``GET /v1/models``: each installed model with its modes and its context window, read from the
catalog the way a launch would run it (a text model's ``ctx_size``, or the operator's own
``[context."<id>"]`` over it, shared out over its slots; 0 for a kind with none)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.core.home import HomeLayout
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.offer import AvailabilityResolver, BackendResolver, ModelOffer
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.server.api.routes.openai.models import ModelsRouter
from omnia_infer.server.services.installed_models import InstalledModels
from omnia_infer.server.services.pool_factory import WorkerPoolFactory
from tests.helpers import fake_probe, gpu

QWEN = "qwen3-1.7b-q4_k_m"
WHISPER = "whisper-small.en"
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


class PreparedOnTheCpu:
    """``EngineService.env_state``: every engine's env is prepared for the CPU."""

    def env_state(self, engine, mode, env, plan=None):
        return "prepared" if mode.value == "cpu" else "not_prepared"


class Weights:
    """``ModelLibrary.is_present`` over a set of model ids whose weights are on disk."""

    def __init__(self, *model_ids):
        self.present = set(model_ids)

    def is_present(self, model_id, variant, folder):
        return model_id in self.present


def _client(tmp_path, config: str = "") -> TestClient:
    home = HomeLayout(tmp_path)
    if config:
        home.config_file.parent.mkdir(parents=True, exist_ok=True)
        home.config_file.write_text(config, encoding="utf-8")
    backends = BackendResolver()
    installed = InstalledModels(
        ModelCatalog(), ModelOffer(backends), AvailabilityResolver(backends),
        Weights(QWEN, WHISPER), home, PreparedOnTheCpu(),
        ModelManager({"cpu": fake_probe([gpu(0, backend="cpu")], backend="cpu")}),
        WorkerPoolFactory(home, InstallRecord(tmp_path / "installed.json"), LINUX), LINUX)
    app = FastAPI()
    app.include_router(ModelsRouter(installed).router())
    return TestClient(app)


def test_a_text_model_reports_its_catalog_context_and_stt_reports_zero(tmp_path):
    response = _client(tmp_path).get("/v1/models")
    assert response.status_code == 200
    models = {m["id"]: m for m in response.json()["data"]}
    assert set(models) == {QWEN, WHISPER}
    assert (models[QWEN]["context_tokens"], models[QWEN]["max_output_tokens"]) == (8192, 0)
    assert (models[WHISPER]["context_tokens"], models[WHISPER]["max_output_tokens"]) == (0, 0)


def test_one_model_reports_it_too(tmp_path):
    response = _client(tmp_path).get(f"/v1/models/{QWEN}")
    assert response.json()["context_tokens"] == 8192


def test_the_operators_context_settings_are_reported_per_request(tmp_path):
    config = f'[context."{QWEN}"]\nctx_size = 32768\nparallel = 2\n'
    models = {m["id"]: m for m in _client(tmp_path, config).get("/v1/models").json()["data"]}
    assert models[QWEN]["context_tokens"] == 16384
