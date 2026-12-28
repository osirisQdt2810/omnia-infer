"""``InstalledModels``: a model is usable in a mode once it is offered, its engine's env is
prepared and its weights are installed; the request's mode header picks the mode, or the policy
does (loaded now, else GPU, else CPU); a pool is built and registered once, on first use."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.models.installed import InstalledModels
from omnia_infer.coordinator.models.pool_factory import PendingRegistration
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import BadRequest, NotConfigured
from omnia_infer.core.failures import (
    ModelNotInstalled,
    ModelNotOffered,
    ModelNotPrepared,
    UnknownModel,
)
from omnia_infer.core.home import ContextStore, HomeLayout
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import (
    AvailabilityResolver,
    BackendResolver,
    ModelFilter,
    ModelOffer,
)
from tests.fakes.asking import to_model
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, fake_probe, gpu

QWEN = "qwen3-1.7b-q4_k_m"
#: A Mac: llama.cpp runs there on the CPU and on the GPU (Metal), each its own env.
MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 65536))


class Prepared:
    """``EngineService.env_state`` over a set of prepared ``(engine, mode)``."""

    def __init__(self, *pairs):
        self.pairs = set(pairs)

    def env_state(self, engine, mode, env, plan=None):
        return "prepared" if (engine, mode.value) in self.pairs else "not_prepared"


class Weights:
    """``ModelLibrary.is_present`` over a set of model ids whose weights are on disk."""

    def __init__(self, *model_ids):
        self.present = set(model_ids)

    def is_present(self, model_id, variant, folder):
        return model_id in self.present


class Factory:
    """``ReplicaPoolFactory``, counting what it builds."""

    def __init__(self, logs):
        self.logs = logs
        self.built = []
        self.context_store = ContextStore(logs / "config.toml")

    def build(self, spec, mode, variant):
        self.built.append(ModelRef(spec.id, mode))
        pool = ReplicaPool(spec.id, 0, launch_factory=lambda p, d, o: None)
        probe = "nvidia" if mode is Mode.GPU else "cpu"
        return PendingRegistration(ModelRef(spec.id, mode), spec.kind.value, pool, probe,
                                   variant.engine)

    def context_tokens(self, spec, mode, variant):
        return variant.ctx_size

    def hand_context_tokens(self, spec):
        return spec.options.get("max_model_len", 0)

    def build_hand(self, spec):
        if spec.engine == "no-such-engine":
            raise KeyError(spec.engine)
        pool = ReplicaPool(spec.id, 0, launch_factory=lambda p, d, o: None)
        return PendingRegistration(ModelRef(spec.id, Mode.GPU), spec.kind, pool, "nvidia",
                                   spec.engine)


def _installed(tmp_path, *, prepared=(("llamacpp", "cpu"), ("llamacpp", "gpu")),
               weights=(QWEN,), model_filter=None):
    backends = BackendResolver()
    manager = local_manager({"cpu": fake_probe([gpu(0, backend="cpu")], backend="cpu"),
                            "nvidia": fake_probe([gpu(0)])})
    factory = Factory(tmp_path)
    installed = InstalledModels(ModelCatalog(), ModelOffer(backends),
                                AvailabilityResolver(backends, model_filter), Weights(*weights),
                                HomeLayout(tmp_path), Prepared(*prepared), manager, factory,
                                MAC, model_filter)
    return installed, manager, factory


class TestTheModeHeader:
    def test_a_mode_it_is_installed_in_is_taken_as_asked(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        assert installed.resolve("text", QWEN, Mode.CPU) == ModelRef(QWEN, Mode.CPU)

    def test_a_mode_whose_env_is_not_prepared_is_model_not_prepared(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, prepared=[("llamacpp", "cpu")])
        with pytest.raises(ModelNotPrepared) as refused:
            installed.resolve("text", QWEN, Mode.GPU)
        assert refused.value.status == 409 and refused.value.extra["mode"] == "gpu"

    def test_a_model_not_installed_is_model_not_installed_no_fallback(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, weights=())
        with pytest.raises(ModelNotInstalled) as refused:
            installed.resolve("text", QWEN, Mode.CPU)
        assert refused.value.status == 404
        assert refused.value.extra == {"model": QWEN, "mode": "cpu"}

    def test_a_mode_the_filter_does_not_offer_is_model_not_offered(self, tmp_path):
        installed, _manager, _factory = _installed(
            tmp_path, model_filter=ModelFilter.from_env_or_config(f"{QWEN}@cpu"))
        with pytest.raises(ModelNotOffered):
            installed.resolve("text", QWEN, Mode.GPU)


class TestTheModePolicy:
    def test_the_gpu_is_preferred_when_it_is_installed_there(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        assert installed.resolve("text", QWEN) == ModelRef(QWEN, Mode.GPU)

    def test_the_cpu_when_the_gpu_is_not_prepared(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, prepared=[("llamacpp", "cpu")])
        assert installed.resolve("text", QWEN) == ModelRef(QWEN, Mode.CPU)

    async def test_the_mode_it_is_loaded_in_now_comes_first(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        installed, manager, _factory = _installed(tmp_path)
        installed.ensure(ModelRef(QWEN, Mode.CPU))
        await to_model(manager, ModelRef(QWEN, Mode.CPU), "POST", "/x", b"{}", {})
        assert installed.resolve("text", QWEN) == ModelRef(QWEN, Mode.CPU)

    def test_installed_nowhere_prepared_is_model_not_prepared(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, prepared=())
        with pytest.raises(ModelNotPrepared):
            installed.resolve("text", QWEN)

    def test_installed_nowhere_is_model_not_installed(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, weights=())
        with pytest.raises(ModelNotInstalled) as refused:
            installed.resolve("text", QWEN)
        assert refused.value.extra["mode"] == ""

    def test_filtered_out_everywhere_is_model_not_offered(self, tmp_path):
        installed, _manager, _factory = _installed(
            tmp_path, model_filter=ModelFilter.from_env_or_config("stt:*"))
        with pytest.raises(ModelNotOffered):
            installed.resolve("text", QWEN)


class TestNamingAModel:
    def test_an_id_nothing_pinned_knows_is_unknown_model(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        with pytest.raises(UnknownModel):
            installed.resolve("text", "no-such-model")

    def test_an_id_an_older_version_had_says_what_to_use_now(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        with pytest.raises(UnknownModel, match="gone since 1.8.*Use vieneu-tts-v3-turbo"):
            installed.resolve("tts", "viet-tts")

    def test_a_model_of_another_kind_is_a_bad_request(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        with pytest.raises(BadRequest, match="is a text model, not a stt one"):
            installed.resolve("stt", QWEN)

    def test_no_model_named_takes_the_kinds_first_installed_one(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        assert installed.resolve("text", "") == ModelRef(QWEN, Mode.GPU)

    def test_no_model_named_and_none_installed_is_not_configured(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, weights=())
        with pytest.raises(NotConfigured, match="no text model is installed"):
            installed.resolve("text", "")


class TestPools:
    async def test_a_pool_is_built_once_however_many_requests_ensure_it(self, tmp_path):
        installed, manager, factory = _installed(tmp_path)
        ref = ModelRef(QWEN, Mode.GPU)

        async def ensure():
            installed.ensure(ref)

        await asyncio.gather(*(ensure() for _ in range(5)))
        assert factory.built == [ref] and manager.registered(ref)

    def test_both_modes_of_one_model_are_separate_pools(self, tmp_path):
        installed, manager, factory = _installed(tmp_path)
        installed.ensure(ModelRef(QWEN, Mode.CPU))
        installed.ensure(ModelRef(QWEN, Mode.GPU))
        assert len(factory.built) == 2
        assert manager.registered(ModelRef(QWEN, Mode.CPU))
        assert manager.registered(ModelRef(QWEN, Mode.GPU))


class TestHandModels:
    CONFIG = """
[[models]]
id = "my-vllm"
kind = "text"
engine = "vllm"

[models.options]
model = "Qwen/Qwen2.5-14B-Instruct-AWQ"
max_model_len = 32768

[[models]]
id = "ghost"
kind = "text"
engine = "no-such-engine"
"""

    def test_each_registers_as_written_and_an_unknown_engine_is_skipped(self, tmp_path):
        (tmp_path / "config.toml").write_text(self.CONFIG, encoding="utf-8")
        installed, manager, _factory = _installed(tmp_path, weights=())
        installed.register_hand_models()
        assert manager.registered(ModelRef("my-vllm", Mode.GPU))
        assert not manager.registered(ModelRef("ghost", Mode.GPU))
        assert installed.resolve("text", "") == ModelRef("my-vllm", Mode.GPU)
        assert installed.resolve("text", "my-vllm") == ModelRef("my-vllm", Mode.GPU)
        with pytest.raises(ModelNotInstalled):
            installed.resolve("text", "my-vllm", Mode.CPU)

    def test_a_listed_hand_model_says_its_own_context(self, tmp_path):
        (tmp_path / "config.toml").write_text(self.CONFIG, encoding="utf-8")
        installed, _manager, _factory = _installed(tmp_path, weights=())
        installed.register_hand_models()
        [model] = installed.listing()
        assert (model.id, model.context_tokens) == ("my-vllm", 32768)

    def test_a_home_with_no_config_registers_nothing(self, tmp_path):
        installed, manager, _factory = _installed(tmp_path)
        installed.register_hand_models()
        assert manager.engines_in_use() == frozenset()


class TestListing:
    def test_lists_installed_models_one_per_id_with_their_modes(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path, prepared=[("llamacpp", "cpu")])
        [model] = installed.listing()
        assert (model.id, model.kind, model.modes, model.loaded_modes) == (
            QWEN, "text", ("cpu",), ())

    def test_each_says_its_context_and_no_output_cap(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        [model] = installed.listing()
        assert (model.context_tokens, model.max_output_tokens) == (8192, 0)

    def test_a_catalog_model_says_its_capabilities_and_a_hand_one_none(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        [model] = installed.listing()
        assert model.capabilities == installed.catalog.get(QWEN).capabilities == ()
        assert model.stream_languages == ()

    def test_a_kind_filters_it(self, tmp_path):
        installed, _manager, _factory = _installed(tmp_path)
        assert installed.listing("stt") == []
        assert [m.id for m in installed.listing("text")] == [QWEN]

    def test_a_model_filtered_out_is_never_listed(self, tmp_path):
        installed, _manager, _factory = _installed(
            tmp_path, model_filter=ModelFilter.from_env_or_config(f"-{QWEN}"))
        assert installed.listing() == []
