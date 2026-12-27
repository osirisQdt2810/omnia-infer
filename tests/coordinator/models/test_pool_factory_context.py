"""``ReplicaPoolFactory`` with an operator's ``[context."<id>"]``: the engine lays it over the
catalog's and checks it, the window one request gets follows it, and the memory placement asks
for follows its KV cache (read from the GGUF's own header), so a window that cannot fit on a card
is refused there, and the same window in q8_0 is seated."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.coordinator.models.pool_factory import ReplicaPoolFactory
from omnia_infer.coordinator.placement.placement import EngineBusy, Placement
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ContextStore, HomeLayout
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.library.install.state.engines import InstallRecord
from tests.fakes.agent import FakeAgent
from tests.helpers import GEMMA4_GGUF, QWEN3_4B_GGUF, fake_probe, gpu, write_gguf

QWEN = "qwen3-4b-instruct-2507-q4_k_m"
GEMMA = "gemma-4-26b-a4b-it"
CUDA = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768))
HEADERS = {QWEN: QWEN3_4B_GGUF, GEMMA: GEMMA4_GGUF}


class Server:
    """One home: its ``config.toml``, and the GGUF headers of the models it has installed."""

    def __init__(self, tmp_path, config: str = "", *, installed=(QWEN, GEMMA), **environ):
        self.home = HomeLayout(tmp_path)
        self.home.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.home.config_file.write_text(config, encoding="utf-8")
        self.catalog = ModelCatalog()
        for model_id in installed:
            variant = self._variant(model_id, Mode.GPU)
            asset = variant.assets[0]
            write_gguf(self.home.model_dir("text", model_id) / (asset.path or asset.name),
                       HEADERS[model_id])
        self.factory = ReplicaPoolFactory(self.home, InstallRecord(tmp_path / "installed.json"),
                                         CUDA, context_store=ContextStore(
                                             self.home.config_file, environ=environ))

    def _variant(self, model_id: str, mode: Mode):
        return ModelOffer(BackendResolver()).resolve(self.catalog.get(model_id), mode, CUDA)

    def served(self, model_id: str, mode: Mode = Mode.GPU):
        spec = self.catalog.get(model_id)
        return self.factory.served(spec, mode, self._variant(model_id, mode))

    def context_tokens(self, model_id: str, mode: Mode = Mode.GPU) -> int:
        spec = self.catalog.get(model_id)
        return self.factory.context_tokens(spec, mode, self._variant(model_id, mode))

    def build(self, model_id: str, mode: Mode = Mode.GPU):
        spec = self.catalog.get(model_id)
        return self.factory.build(spec, mode, self._variant(model_id, mode))


def _table(model_id: str, **settings) -> str:
    lines = [f'[context."{model_id}"]']
    lines += [f"{key} = {value!r}".replace("'", '"') for key, value in settings.items()]
    return "\n".join(lines) + "\n"


class TestTheWindow:
    def test_nothing_set_keeps_the_catalogs(self, tmp_path):
        server = Server(tmp_path)
        assert server.context_tokens(QWEN) == 8192
        assert server.served(QWEN).required_mib == 3900

    def test_a_models_ctx_size_is_its_launch_and_its_window(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=32768))
        assert server.context_tokens(QWEN) == 32768
        launch = server.build(QWEN).pool._launch_factory(9000, gpu(0))
        assert launch.argv[launch.argv.index("-c") + 1] == "32768"

    def test_the_environment_sizes_every_model_its_table_leaves(self, tmp_path):
        server = Server(tmp_path, _table(GEMMA, parallel=1), OMNIA_INFER_CTX_SIZE="65536")
        assert (server.context_tokens(QWEN), server.context_tokens(GEMMA)) == (65536, 65536)

    def test_gemmas_two_slots_each_get_half(self, tmp_path):
        server = Server(tmp_path, _table(GEMMA, ctx_size=262144))
        assert server.context_tokens(GEMMA) == 131072

    def test_parallel_is_how_many_requests_the_pool_sends_at_once(self, tmp_path):
        assert Server(tmp_path).build(GEMMA).pool.max_concurrency == 2
        server = Server(tmp_path, _table(QWEN, parallel=3))
        assert server.build(QWEN).pool.max_concurrency == 3

    def test_an_np_in_its_engines_extra_args_counts_too(self, tmp_path):
        server = Server(tmp_path, '[engines.llamacpp]\nextra_args = ["-np", "4"]\n')
        assert server.build(QWEN).pool.max_concurrency == 4

    def test_a_window_beyond_the_trained_context_is_a_config_error(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=524288))
        with pytest.raises(ConfigError, match="beyond the 262144 it was trained on"):
            server.served(QWEN)
        assert server.context_tokens(QWEN) == 0

    def test_settings_on_a_model_of_another_kind_are_never_read(self, tmp_path):
        server = Server(tmp_path, _table("whisper-small.en", ctx_size=1), installed=())
        assert server.context_tokens("whisper-small.en", Mode.CPU) == 0


class TestTheMemoryPlacementAsksFor:
    """The catalog's figure, less the KV cache of its own window, plus the configured one."""

    def test_qwen_at_32k_adds_the_cache_beyond_the_catalogs_8192(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=32768))
        assert server.served(QWEN).required_mib == 3900 - 1152 + 4608
        assert server.build(QWEN).pool.required_mib == 7356

    def test_gemma_at_128k_a_slot(self, tmp_path):
        f16 = Server(tmp_path, _table(GEMMA, ctx_size=262144)).served(GEMMA)
        q8 = Server(tmp_path, _table(GEMMA, ctx_size=262144, kv_cache_type="q8_0")).served(GEMMA)
        assert (f16.required_mib, q8.required_mib) == (19000 - 920 + 5720, 19000 - 920 + 3039)

    def test_a_smaller_window_asks_for_less(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=4096))
        assert server.served(QWEN).required_mib == 3900 - 1152 + 576

    def test_without_a_header_to_read_the_catalogs_figure_is_kept(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=32768), installed=())
        assert server.served(QWEN).required_mib == 3900

    def test_the_cpu_asks_for_no_device_memory(self, tmp_path):
        server = Server(tmp_path, _table(QWEN, ctx_size=32768))
        assert server.served(QWEN, Mode.CPU).required_mib == 0

    async def test_a_window_that_cannot_fit_is_refused_and_q8_0_is_seated(self, tmp_path):
        """A 24 GB card with 2 GB already taken by the desktop."""
        probe = fake_probe([gpu(0, used=2000, total=24564)])
        probe.exclusive = True
        placement = Placement(probe, FakeAgent({}), max_offload=0.0)
        f16 = Server(tmp_path, _table(GEMMA, ctx_size=262144)).build(GEMMA).pool
        with pytest.raises(EngineBusy):
            await placement.place(f16.required_mib, lambda: [])
        q8 = Server(tmp_path, _table(GEMMA, ctx_size=262144, kv_cache_type="q8_0")).build(
            GEMMA).pool
        seat = await placement.place(q8.required_mib, lambda: [])
        seat.release()
        assert seat.device.index == 0

    def test_the_launch_carries_the_cache_type(self, tmp_path):
        server = Server(tmp_path, _table(GEMMA, ctx_size=262144, kv_cache_type="q8_0"))
        launch = server.build(GEMMA).pool._launch_factory(9000, gpu(0))
        argv = list(launch.argv)
        assert argv[argv.index("-ctk") + 1] == "q8_0" and argv[argv.index("-np") + 1] == "2"


class TestAMacsVllmMetalWindow:
    """vllm-metal on a 16 GB Mac (budget: half its memory): the memory placement asks for
    follows its padded KV cache, and a window beyond the budget is served shorter, not refused
    at start."""

    MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))

    def _factory(self, tmp_path, config: str):
        home = HomeLayout(tmp_path)
        home.config_file.parent.mkdir(parents=True, exist_ok=True)
        home.config_file.write_text(config, encoding="utf-8")
        factory = ReplicaPoolFactory(home, InstallRecord(tmp_path / "installed.json"), self.MAC,
                                    context_store=ContextStore(home.config_file, environ={}))
        spec = ModelCatalog().get(QWEN)
        variant = next(v for v in spec.variants if v.engine == "vllm_metal")
        return factory, spec, variant

    def test_32k_asks_for_its_padded_cache_and_keeps_its_window(self, tmp_path):
        factory, spec, variant = self._factory(tmp_path, _table(QWEN, ctx_size=32768))
        served = factory.served(spec, Mode.GPU, variant)
        assert served.required_mib == 4800 - 1536 + 4703
        assert factory.context_tokens(spec, Mode.GPU, variant) == 32768

    def test_a_window_beyond_the_budget_is_served_as_long_as_fits(self, tmp_path):
        factory, spec, variant = self._factory(tmp_path, _table(QWEN, ctx_size=65536))
        served = factory.served(spec, Mode.GPU, variant)
        assert served.required_mib <= 8192
        assert factory.context_tokens(spec, Mode.GPU, variant) == 34336
