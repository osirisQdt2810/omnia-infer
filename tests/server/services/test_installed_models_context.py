"""``InstalledModels.check_context``: at start, every ``[context."<id>"]`` names a catalog text
model by its id, and every installed text model can run with what it sets: else a config error
then, not a failed request later. A request that still meets one (the table edited while
serving) is answered ``not_configured``. A table for an id a hand ``[[models]]`` entry takes
changes nothing, and ``serve`` says so once at start."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.client.schemas.values import Kind, Mode, ModelRef
from omnia_infer.core.errors import ConfigError, NotConfigured
from omnia_infer.core.home import ContextStore, HomeLayout
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.inference.catalog.offer import AvailabilityResolver, BackendResolver, ModelOffer
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.server.services.installed_models import InstalledModels
from omnia_infer.server.services.pool_factory import WorkerPoolFactory
from tests.helpers import QWEN3_4B_GGUF, fake_probe, gpu, write_gguf

QWEN = "qwen3-4b-instruct-2507-q4_k_m"
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


class PreparedOnTheCpu:
    def env_state(self, engine, mode, env, plan=None):
        return "prepared" if mode.value == "cpu" else "not_prepared"


class Weights:
    def __init__(self, *model_ids):
        self.present = set(model_ids)

    def is_present(self, model_id, variant, folder):
        return model_id in self.present


def _installed(tmp_path, config: str, *, installed=(QWEN,), catalog=None, **environ):
    home = HomeLayout(tmp_path)
    home.config_file.parent.mkdir(parents=True, exist_ok=True)
    home.config_file.write_text(config, encoding="utf-8")
    catalog = catalog or ModelCatalog()
    if QWEN in installed:
        asset = next(v for v in catalog.get(QWEN).variants if v.engine == "llamacpp").assets[0]
        write_gguf(home.model_dir("text", QWEN) / asset.name,
                   {**QWEN3_4B_GGUF, "qwen3.context_length": 40960})
    backends = BackendResolver()
    factory = WorkerPoolFactory(home, InstallRecord(tmp_path / "installed.json"), LINUX,
                                context_store=ContextStore(home.config_file, environ=environ))
    return InstalledModels(catalog, ModelOffer(backends), AvailabilityResolver(backends),
                           Weights(*installed), home, PreparedOnTheCpu(),
                           ModelManager({"cpu": fake_probe([gpu(0, backend="cpu")],
                                                           backend="cpu")}),
                           factory, LINUX)


def test_settings_an_installed_model_can_run_pass(tmp_path):
    _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 32768\n').check_context()


def test_a_window_beyond_what_an_installed_model_was_trained_on_fails(tmp_path):
    installed = _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 65536\n')
    with pytest.raises(ConfigError, match="65536 tokens, beyond the 40960 it was trained on"):
        installed.check_context()


def test_the_environment_is_checked_against_every_installed_model(tmp_path):
    with pytest.raises(ConfigError, match="OMNIA_INFER_CTX_SIZE"):
        _installed(tmp_path, "", OMNIA_INFER_CTX_SIZE="65536").check_context()


def test_a_model_not_installed_cannot_be_checked_yet(tmp_path):
    _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 65536\n',
               installed=()).check_context()


@pytest.mark.parametrize("config, says", [
    ('[context."qwen9"]\nctx_size = 8192\n', "no pinned model has the id 'qwen9'"),
    ('[context."whisper-small.en"]\nctx_size = 8192\n', "is a stt model"),
    (f'[context."{QWEN}"]\nparallel = 0\n', "parallel must be a whole number"),
])
def test_a_table_that_names_no_text_model_or_holds_a_bad_value_fails(tmp_path, config, says):
    with pytest.raises(ConfigError, match=says):
        _installed(tmp_path, config).check_context()


def test_a_model_is_named_by_its_id_not_an_alias(tmp_path):
    spec = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT", aliases=("old-m",),
                     variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                            fit={Mode.CPU: ModeFit(1)}),))
    installed = _installed(tmp_path, '[context."old-m"]\nctx_size = 8192\n', installed=(),
                           catalog=ModelCatalog([spec]))
    with pytest.raises(ConfigError, match="name it by its id, 'm'"):
        installed.check_context()


def test_a_request_meeting_settings_it_cannot_run_is_not_configured(tmp_path):
    installed = _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 65536\n')
    with pytest.raises(NotConfigured, match="config.toml"):
        installed.ensure(ModelRef(QWEN, Mode.CPU))
    assert installed.context_tokens(installed.catalog.get(QWEN), Mode.CPU,
                                    installed.state(installed.catalog.get(QWEN),
                                                    Mode.CPU).variant) == 0


class TestAHandModelShadowsItsContext:
    HAND = f"""
[[models]]
id = "{QWEN}"
kind = "text"
engine = "llamacpp"

[models.options]
model = "/weights/qwen3.gguf"
"""

    def test_a_table_for_a_hand_models_id_is_warned_about_once(self, tmp_path, caplog):
        installed = _installed(tmp_path, f'{self.HAND}\n[context."{QWEN}"]\nctx_size = 8192\n')
        with caplog.at_level(logging.WARNING, "omnia_infer.server.services.installed_models"):
            installed.register_hand_models()
        [warning] = [r.getMessage() for r in caplog.records if "[context." in r.getMessage()]
        assert f'[context."{QWEN}"] has no effect' in warning

    def test_a_hand_model_with_no_table_says_nothing(self, tmp_path, caplog):
        installed = _installed(tmp_path, self.HAND)
        with caplog.at_level(logging.WARNING, "omnia_infer.server.services.installed_models"):
            installed.register_hand_models()
        assert not [r for r in caplog.records if "[context." in r.getMessage()]


class TestASettingTheSelectedEngineDoesNotUseIsIgnored:
    """A stale or another engine's ``[context]`` key never stops the gateway: the engine that
    serves the model ignores it, ``serve`` warns once at start naming the model, the engine and
    the keys, and ``/admin/status`` carries the same line."""

    MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384),
                      macos="15.6")
    LLAMACPP_TABLE = '[context."m"]\nctx_size = 8192\nparallel = 2\nkv_cache_type = "q8_0"\n'

    class Prepared:
        def env_state(self, engine, mode, env, plan=None):
            return "prepared"

    def _on_a_mac_gpu(self, tmp_path, engine: str, config: str) -> InstalledModels:
        spec = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                         variants=(ModelVariant(engine, (Mode.GPU,), fit={Mode.GPU: ModeFit(1)},
                                                options={"model": "/weights/m"}),))
        home = HomeLayout(tmp_path)
        home.config_file.parent.mkdir(parents=True, exist_ok=True)
        home.config_file.write_text(config, encoding="utf-8")
        backends = BackendResolver()
        factory = WorkerPoolFactory(home, InstallRecord(tmp_path / "installed.json"), self.MAC,
                                    context_store=ContextStore(home.config_file, environ={}))
        return InstalledModels(ModelCatalog([spec]), ModelOffer(backends),
                               AvailabilityResolver(backends), Weights("m"), home,
                               self.Prepared(), ModelManager({"gpu": fake_probe([gpu(0)])}),
                               factory, self.MAC)

    @pytest.mark.parametrize("engine, label, keys", [
        ("mlx", "MLX", "ctx_size, parallel, kv_cache_type"),
        ("vllm_metal", "vLLM (Metal)", "kv_cache_type"),
    ])
    def test_it_warns_once_and_starts(self, tmp_path, caplog, engine, label, keys):
        installed = self._on_a_mac_gpu(tmp_path, engine, self.LLAMACPP_TABLE)
        with caplog.at_level(logging.WARNING, "omnia_infer.server.services.installed_models"):
            installed.check_context()
        said = f'[context."m"]: {label} does not use {keys} (set for another engine); ignored'
        assert [r.getMessage() for r in caplog.records] == [said]
        assert installed.context_warnings() == [said]

    def test_vllm_metal_still_runs_the_keys_it_uses(self, tmp_path):
        installed = self._on_a_mac_gpu(tmp_path, "vllm_metal", self.LLAMACPP_TABLE)
        spec = installed.catalog.get("m")
        served = installed.served(spec, Mode.GPU, installed.state(spec, Mode.GPU).variant)
        assert (served.ctx_size, served.parallel, served.kv_cache_type) == (8192, 2, "")

    def test_the_environment_s_ctx_size_is_named_as_such(self, tmp_path):
        installed = self._on_a_mac_gpu(tmp_path, "mlx", "")
        installed.pool_factory.context_store = ContextStore(
            installed.home.config_file, environ={"OMNIA_INFER_CTX_SIZE": "8192"})
        assert installed.context_warnings() == [
            "OMNIA_INFER_CTX_SIZE: MLX does not use ctx_size (set for another engine); ignored"]

    def test_a_table_without_ctx_size_names_the_environment_s_too(self, tmp_path):
        installed = self._on_a_mac_gpu(tmp_path, "mlx", '[context."m"]\nparallel = 2\n')
        installed.pool_factory.context_store = ContextStore(
            installed.home.config_file, environ={"OMNIA_INFER_CTX_SIZE": "8192"})
        assert installed.context_warnings() == [
            '[context."m"] and OMNIA_INFER_CTX_SIZE: MLX does not use ctx_size, parallel '
            '(set for another engine); ignored']

    def test_a_config_that_does_not_parse_warns_nothing_here(self, tmp_path):
        installed = self._on_a_mac_gpu(tmp_path, "mlx", "[context.\nnot toml")
        assert installed.context_warnings() == []

    def test_each_engine_of_a_model_warns_once(self, tmp_path):
        spec = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT", variants=(
            ModelVariant("mlx", (Mode.GPU,), fit={Mode.GPU: ModeFit(1)},
                         options={"model": "/weights/m"}),
            ModelVariant("llamacpp", (Mode.CPU,), fit={Mode.CPU: ModeFit(1)},
                         options={"model": "/weights/m"})))
        installed = self._on_a_mac_gpu(tmp_path, "mlx", self.LLAMACPP_TABLE)
        installed.catalog = ModelCatalog([spec])
        warnings = installed.context_warnings()
        assert len(warnings) == len({w.split(": ")[1].split(" does")[0] for w in warnings})

    def test_an_engine_that_uses_every_key_says_nothing(self, tmp_path):
        assert _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 8192\n'
                                    'kv_cache_type = "q8_0"\n').context_warnings() == []


def test_a_bad_value_for_llamacpp_which_uses_it_is_still_an_error(tmp_path):
    installed = _installed(tmp_path, f'[context."{QWEN}"]\nctx_size = 4\nparallel = 8\n')
    with pytest.raises(ConfigError, match="leaves no room for a request"):
        installed.check_context()
