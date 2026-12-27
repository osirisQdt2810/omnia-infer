"""``VllmMetalEngine`` (D42): vLLM through its Metal plugin, on Apple silicon's GPU only. Its
argv is vLLM's minus what only CUDA has (no KV events, no CPU tier, no offload, no fp8 cache),
with a sized KV cache instead of a share of the card; it batches continuously up to 16 sequences
unless told otherwise, and its gauges are vLLM's own names."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE
from omnia_infer.core.contracts.engine.gauges import EngineLoad
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ContextSettings
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine
from omnia_infer.engines.text.backends.vllm_metal.engine import (
    DEFAULT_MAX_NUM_SEQS,
    KV_BLOCK_TOKENS,
    VllmMetalEngine,
)
from omnia_infer.engines.text.backends.vllm_metal.options import KV_CACHE_GIB, VllmMetalOptions

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384, exclusive=True)
ROOT = Path(__file__).resolve().parents[5]
#: vllm-metal 0.35's own ``/metrics``, as it served Qwen3 4B on an M4 (excerpt).
METAL_METRICS = b"""\
vllm:num_requests_running{engine="0",model_name="q"} 2.0
vllm:num_requests_waiting{engine="0",model_name="q"} 1.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="q",reason="capacity"} 1.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="q",reason="deferred"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="q"} 0.25
"""


def _model(**options) -> ServedModel:
    return ServedModel(id="qwen3-4b", kind="text", mode="gpu", required_mib=4600,
                       options={"model": "/models/qwen/mlx", **options})


def _launch(tmp_path, model):
    return VllmMetalEngine().launch(model, APPLE, EngineEnv(tmp_path / "env", tmp_path / "m"),
                                    9000)


def _flag(argv, flag):
    argv = list(argv)
    return argv[argv.index(flag) + 1]


class TestBuilds:
    def test_it_is_registered_under_its_module_s_name(self):
        assert ENGINES.get("vllm_metal") is VllmMetalEngine
        assert VllmMetalEngine.label == "vLLM (Metal)"

    def test_an_apple_silicon_gpu_gets_its_pinned_lock_on_python_3_12(self):
        steps = VllmMetalEngine().requirements(Mode.GPU, MAC).steps
        assert steps[0] == PythonRequirement((3, 12), (3, 13))
        assert steps[1] == PipLockRequirement("vllm_metal", "macos", "arm64", "metal", 520)
        assert VllmMetalEngine().support(Mode.GPU, MAC).supported

    @pytest.mark.parametrize("platform", [
        Platform("macos", "arm64", "cpu"), Platform("macos", "x86_64", "cpu"),
        Platform("linux", "x86_64", "cuda"), Platform("linux", "x86_64", "cpu"),
        Platform("windows", "x86_64", "cuda"), Platform("windows", "x86_64", "cpu")])
    @pytest.mark.parametrize("mode", [Mode.GPU, Mode.CPU])
    def test_nothing_else_has_a_build(self, platform, mode):
        env = Environment(platform, MemoryModel("discrete", 16384))
        support = VllmMetalEngine().support(mode, env)
        assert (support.supported, support.reason_code) == (False, "no_build")
        assert not VllmMetalEngine().requirements(mode, env).steps

    def test_a_mac_older_than_macos_15_cannot_run_it_and_says_why(self):
        old = dataclasses.replace(MAC, macos="14.7")
        support = VllmMetalEngine().support(Mode.GPU, old)
        assert (support.supported, support.reason_code) == (False, "unsupported_host")
        assert support.reason == "macOS 14.7 < 15.0"
        assert VllmMetalEngine().support(Mode.GPU, dataclasses.replace(MAC, macos="15.6")).supported

    def test_the_mac_cpu_mode_has_no_build_either(self):
        assert VllmMetalEngine().support(Mode.CPU, MAC).reason_code == "no_build"


class TestLaunch:
    def test_vllm_s_serve_with_a_sized_kv_cache_and_no_cuda_flags(self, tmp_path):
        launch = _launch(tmp_path, _model())
        argv = launch.argv
        assert list(argv[1:9]) == ["-m", "vllm.entrypoints.cli.main", "serve",
                                   "/models/qwen/mlx", "--host", "127.0.0.1", "--port", "9000"]
        assert _flag(argv, "--served-model-name") == "qwen3-4b"
        assert _flag(argv, "--max-model-len") == "4096"
        assert _flag(argv, "--gpu-memory-utilization") == "0.9"
        assert _flag(argv, "--kv-cache-memory-bytes") == str(int(KV_CACHE_GIB * 1024 ** 3))
        for cuda_only in ("--tensor-parallel-size", "--cpu-offload-gb", "--kv-offloading-size",
                          "--kv-events-config", "--enable-prefix-caching", "--kv-cache-dtype"):
            assert cuda_only not in argv
        assert launch.kv_events is None
        assert (launch.device_mib, launch.host_mib) == (0, 0)  # the declared need is what it holds

    def test_the_catalog_s_kv_cache_and_window_reach_the_command_line(self, tmp_path):
        model = dataclasses.replace(_model(kv_cache_gib=1.5), ctx_size=8192)
        argv = _launch(tmp_path, model).argv
        assert _flag(argv, "--kv-cache-memory-bytes") == str(int(1.5 * 1024 ** 3))
        assert _flag(argv, "--max-model-len") == "8192"

    def test_server_and_extra_arguments_come_last(self, tmp_path):
        model = dataclasses.replace(_model(extra_args=("--seed", "1")),
                                    server_args=("--enforce-eager",))
        assert _launch(tmp_path, model).argv[-3:] == ("--enforce-eager", "--seed", "1")

    def test_its_start_probe_is_off_and_a_catalog_pick_runs_offline(self, tmp_path):
        assert _launch(tmp_path, _model()).env == {"VLLM_METAL_KV_COMMIT_PROBE": "0"}
        env = _launch(tmp_path, _model(offline=True)).env
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["HF_HUB_CACHE"] == str(tmp_path / "m" / "huggingface" / "hub")

    @pytest.mark.parametrize("option", [{"kv_events": True}, {"kv_cpu_gib": 4.0},
                                        {"cpu_offload_gb": 1.0}, {"memory_margin_gib": 1.0}])
    def test_cuda_only_options_are_config_errors(self, tmp_path, option):
        with pytest.raises(ConfigError, match="unknown option"):
            _launch(tmp_path, _model(**option))

    @pytest.mark.parametrize("option", [{"kv_cache_gib": 0}, {"gpu_memory_utilization": 1.5}])
    def test_out_of_range_options_are_config_errors(self, tmp_path, option):
        with pytest.raises(ConfigError):
            _launch(tmp_path, _model(**option))

    def test_it_never_offloads(self):
        assert not VllmMetalEngine().can_offload(_model())
        assert not VllmMetalEngine().publishes_kv_events(
            dataclasses.replace(_model(kv_events=True), max_replicas=2))


class TestKvCacheSize:
    """``--kv-cache-memory-bytes``: ``kv_cache_gib``, or one whole window when larger (vLLM
    refuses a cache smaller than one request's window), counted as vLLM counts it: whole blocks,
    the null block, and headroom."""

    PER_TOKEN = 36 * 8 * 128 * 4  # Qwen3 4B: 36 layers x 8 KV heads x 128 x K, V x f16
    BLOCK = KV_BLOCK_TOKENS * PER_TOKEN

    def _model(self, ctx_size=8192, kv_cache_gib=1.5):
        return dataclasses.replace(
            _model(kv_cache_gib=kv_cache_gib, kv_bytes_per_token=self.PER_TOKEN),
            ctx_size=ctx_size)

    def _vllm_starts(self, kv_bytes: int, window: int) -> bool:
        """vLLM 0.35's own check: the cache less the null block holds the window's blocks."""
        return kv_bytes - self.BLOCK >= math.ceil(window / KV_BLOCK_TOKENS) * self.BLOCK

    def test_the_configured_size_when_a_window_fits_in_it(self, tmp_path):
        assert VllmMetalEngine().kv_cache_bytes(self._model()) == int(1.5 * 1024 ** 3)
        assert VllmMetalEngine().kv_cache_mib(self._model()) == 1536
        assert self._vllm_starts(VllmMetalEngine().kv_cache_bytes(self._model()), 8192)

    def test_an_8192_window_alone_is_its_blocks_the_null_block_and_headroom(self):
        model = self._model(kv_cache_gib=0.25)
        kv_bytes = VllmMetalEngine().kv_cache_bytes(model)
        assert kv_bytes == math.ceil((512 + 1) * 1.02) * self.BLOCK
        assert self._vllm_starts(kv_bytes, 8192)

    def test_a_32768_window_has_headroom_over_the_exact_figure_vllm_refused(self, tmp_path):
        """1.1.0 passed exactly 32768 x the per-token bytes; vLLM wanted one block more."""
        model = VllmMetalEngine().with_context(self._model(), ContextSettings(ctx_size=32768),
                                               262144)
        kv_bytes = VllmMetalEngine().kv_cache_bytes(model)
        assert not self._vllm_starts(32768 * self.PER_TOKEN, 32768)
        assert kv_bytes == math.ceil((2048 + 1) * 1.02) * self.BLOCK
        assert self._vllm_starts(kv_bytes, 32768)
        assert kv_bytes >= 32768 * self.PER_TOKEN * 1.02
        assert _flag(_launch(tmp_path, model).argv, "--kv-cache-memory-bytes") == str(kv_bytes)
        assert VllmMetalEngine().kv_cache_mib(model) == 4703

    @pytest.mark.parametrize("window", [1, 16, 17, 4095, 8192, 32752, 32760, 32768, 40000,
                                        131072])
    def test_every_window_starts(self, window):
        model = self._model(window, kv_cache_gib=0.01)
        assert self._vllm_starts(VllmMetalEngine().kv_cache_bytes(model), window)

    def test_without_a_per_token_figure_placement_keeps_the_catalog_s(self):
        assert VllmMetalEngine().kv_cache_mib(_model()) is None

    def test_a_negative_per_token_figure_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="kv_bytes_per_token"):
            _launch(tmp_path, _model(kv_bytes_per_token=-1))


class TestFitted:
    """A window beyond the machine's budget is lowered to the longest that fits, rather than a
    server that cannot start; the memory placement asks for follows it."""

    PER_TOKEN = TestKvCacheSize.PER_TOKEN
    WEIGHTS_MIB = 4800 - 1536  # the catalog's fit, less its 1.5 GiB cache
    BUDGET_MIB = 8192  # half of a 16 GB Mac's memory

    def _model(self, window):
        model = dataclasses.replace(
            _model(kv_cache_gib=1.5, kv_bytes_per_token=self.PER_TOKEN), ctx_size=window)
        kv_mib = VllmMetalEngine().kv_cache_mib(model)
        return dataclasses.replace(model, required_mib=self.WEIGHTS_MIB + kv_mib)

    def test_a_window_that_fits_is_kept(self):
        for window in (8192, 32768):
            model = self._model(window)
            assert model.required_mib <= self.BUDGET_MIB
            assert VllmMetalEngine().fitted(model, self.BUDGET_MIB) == model

    def test_a_window_too_large_for_memory_is_lowered_to_the_longest_that_fits(self, tmp_path):
        model = self._model(65536)
        assert model.required_mib > self.BUDGET_MIB
        fitted = VllmMetalEngine().fitted(model, self.BUDGET_MIB)
        window = VllmMetalEngine().context_tokens(fitted)
        assert window == 34336 and window % KV_BLOCK_TOKENS == 0
        assert fitted.required_mib == self.WEIGHTS_MIB + VllmMetalEngine().kv_cache_mib(fitted)
        assert fitted.required_mib <= self.BUDGET_MIB
        longer = self._model(window + KV_BLOCK_TOKENS)
        assert longer.required_mib > self.BUDGET_MIB  # the longest, not merely one that fits
        argv = _launch(tmp_path, fitted).argv
        assert _flag(argv, "--max-model-len") == "34336"
        assert TestKvCacheSize()._vllm_starts(int(_flag(argv, "--kv-cache-memory-bytes")),
                                              window)

    def test_nothing_changes_where_no_window_would_fit(self):
        model = self._model(65536)
        assert VllmMetalEngine().fitted(model, self.WEIGHTS_MIB + 1000) == model

    def test_nothing_changes_without_a_per_token_figure(self):
        model = dataclasses.replace(_model(), ctx_size=65536, required_mib=99999)
        assert VllmMetalEngine().fitted(model, self.BUDGET_MIB) == model

    def test_other_engines_never_change_it(self):
        model = self._model(65536)
        assert VllmEngine().fitted(model, self.BUDGET_MIB) == model


class TestSequenceLimit:
    def test_it_batches_continuously_up_to_16_by_default(self, tmp_path):
        assert VllmMetalEngine.batching is Batching.CONTINUOUS
        assert DEFAULT_MAX_NUM_SEQS == 16
        assert VllmMetalEngine().sequence_limit(_model()) == 16
        assert _flag(_launch(tmp_path, _model()).argv, "--max-num-seqs") == "16"
        assert VllmEngine().sequence_limit(_model()) == 256  # vLLM's own is unchanged

    def test_parallel_then_its_arguments_win(self, tmp_path):
        assert VllmMetalEngine().sequence_limit(
            dataclasses.replace(_model(), parallel=4)) == 4
        model = _model(extra_args=("--max-num-seqs=8",))
        assert VllmMetalEngine().sequence_limit(model) == 8


class TestContext:
    def test_the_window_and_the_sequences_are_taken(self, tmp_path):
        model = VllmMetalEngine().with_context(_model(), ContextSettings(8192, 4, "f16"), 32768)
        argv = _launch(tmp_path, model).argv
        assert (_flag(argv, "--max-model-len"), _flag(argv, "--max-num-seqs")) == ("8192", "4")

    @pytest.mark.parametrize("kv_cache_type", ["q8_0", "q4_0"])
    def test_a_quantised_kv_cache_is_ignored_not_refused(self, kv_cache_type):
        model = VllmMetalEngine().with_context(
            _model(), ContextSettings(8192, kv_cache_type=kv_cache_type), 32768)
        assert (model.ctx_size, model.kv_cache_type) == (8192, "")


class TestGauges:
    def test_it_reads_vllm_metal_s_own_metrics(self):
        assert VllmMetalEngine.gauges.read(METAL_METRICS) == EngineLoad(2, 1, 0.25)

    def test_the_vllm_gauge_vector_applies_to_it(self):
        vector = json.loads((ROOT / "contracts/conformance/engine/v1/gauges/vllm.json")
                            .read_text(encoding="utf-8"))
        assert AGENT_WIRE.encode(VllmMetalEngine.gauges) == vector["gauges"]


class TestWeights:
    def test_a_catalog_pick_loads_the_mlx_folder_offline(self, tmp_path):
        asset = type("Asset", (), {"path": "mlx/model.safetensors"})()
        variant = type("Variant", (), {"assets": (asset,)})()
        assert VllmMetalEngine().catalog_options(variant, Mode.GPU, tmp_path) == {
            "model": str(tmp_path / "mlx"), "offline": True}

    def test_a_variant_without_assets_names_nothing(self, tmp_path):
        assert VllmMetalEngine().catalog_options(object(), Mode.GPU, tmp_path) == {}

    def test_its_options_default_to_a_gib_of_kv_cache(self):
        assert VllmMetalOptions(model="x").kv_cache_bytes == 1024 ** 3
