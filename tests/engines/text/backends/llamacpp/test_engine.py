"""llama.cpp's bounded offload: with the model's layer count known, the last share of its
layers stays in system RAM (``-ngl`` takes the rest). Its context: ``-c`` shared out over the
parallel slots, one request to a slot; an operator's ``[context]`` settings on its command line,
checked against the trained context, and its KV cache read from the GGUF's own header. Its
binary: where each pinned archive keeps it, which the launch runs unless an operator's wins."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ContextSettings
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import BinaryRequirement
from omnia_infer.engines.text.backends.llamacpp.engine import LlamaCppEngine
from tests.helpers import GEMMA4_GGUF, QWEN3_4B_GGUF, gpu, write_gguf


def _model(**options):
    return ServedModel(id="qwen3", kind="text", mode="gpu", required_mib=3900,
                       options={"model": "/weights/qwen3.gguf", "gpu_layers": 999, **options})


def _env(tmp_path, binary_path="llama-b12977/llama-server"):
    return EngineEnv(tmp_path / "env", tmp_path, binary_path=binary_path)


def test_a_model_with_no_layer_count_cannot_offload():
    assert not LlamaCppEngine().can_offload(_model())


def test_an_offloaded_model_keeps_the_rest_of_its_layers_on_the_gpu(tmp_path):
    engine = LlamaCppEngine()
    model = _model(layers=36)
    assert engine.can_offload(model)
    offloaded = engine.offloaded(model, 0.25)
    assert offloaded.options["gpu_layers"] == 27 and offloaded.required_mib == 2925
    argv = list(engine.launch(offloaded, gpu(0), _env(tmp_path), 8800).argv)
    assert argv[argv.index("-ngl") + 1] == "27"


class TestTheContextOfOneRequest:
    def test_one_slot_holds_the_whole_context(self):
        model = dataclasses.replace(_model(), ctx_size=8192)
        assert LlamaCppEngine().context_tokens(model) == 8192

    def test_parallel_slots_share_it_out(self):
        model = dataclasses.replace(_model(), ctx_size=16384, server_args=("-np", "2", "--jinja"))
        assert LlamaCppEngine().context_tokens(model) == 8192

    def test_a_unified_kv_cache_lets_one_request_use_it_whole(self):
        model = dataclasses.replace(_model(), ctx_size=16384,
                                    server_args=("--parallel", "2", "-kvu"))
        assert LlamaCppEngine().context_tokens(model) == 16384

    def test_without_a_catalog_size_the_option_or_its_default_is_used(self):
        assert LlamaCppEngine().context_tokens(_model()) == 4096
        assert LlamaCppEngine().context_tokens(
            _model(ctx_size=12000, extra_args=["-np", "3"])) == 4000

    def test_the_models_own_parallel_shares_it_out(self):
        model = dataclasses.replace(_model(), ctx_size=32768, parallel=4)
        assert LlamaCppEngine().context_tokens(model) == 8192


def _gguf_model(tmp_path, metadata=QWEN3_4B_GGUF, **fields):
    path = write_gguf(tmp_path / "qwen3.gguf", metadata)
    return dataclasses.replace(_model(), options={"model": str(path), "gpu_layers": 999},
                               **{"ctx_size": 8192, **fields})


class TestContextSettings:
    """``[context."<id>"]`` laid over the catalog's: ``-c``, ``-np`` and ``-ctk``/``-ctv`` on
    the command line, checked against the context the GGUF says it was trained on."""

    def test_the_command_line_carries_the_window_the_slots_and_the_cache_type(self, tmp_path):
        model = LlamaCppEngine().with_context(_gguf_model(tmp_path),
                                              ContextSettings(32768, 2, "q8_0"))
        argv = list(LlamaCppEngine().launch(model, gpu(0), _env(tmp_path), 8800).argv)
        assert argv[argv.index("-c") + 1] == "32768"
        assert argv[argv.index("-np") + 1] == "2"
        assert argv[argv.index("-ctk") + 1] == argv[argv.index("-ctv") + 1] == "q8_0"

    def test_nothing_set_adds_no_slots_or_cache_type(self, tmp_path):
        argv = LlamaCppEngine().launch(_gguf_model(tmp_path), gpu(0), _env(tmp_path),
                                       8800).argv
        assert "-np" not in argv and "-ctk" not in argv

    def test_a_setting_left_out_keeps_the_catalogs(self, tmp_path):
        model = LlamaCppEngine().with_context(_gguf_model(tmp_path, parallel=2),
                                              ContextSettings(ctx_size=65536))
        assert (model.ctx_size, model.parallel, model.kv_cache_type) == (65536, 2, "")

    def test_a_window_beyond_the_trained_context_is_a_config_error(self, tmp_path):
        metadata = {**QWEN3_4B_GGUF, "qwen3.context_length": 40960}
        with pytest.raises(ConfigError, match="65536 tokens, beyond the 40960"):
            LlamaCppEngine().with_context(_gguf_model(tmp_path, metadata),
                                          ContextSettings(ctx_size=65536))

    def test_slots_bring_each_requests_window_back_within_it(self, tmp_path):
        metadata = {**QWEN3_4B_GGUF, "qwen3.context_length": 40960}
        model = LlamaCppEngine().with_context(_gguf_model(tmp_path, metadata),
                                              ContextSettings(65536, 2))
        assert LlamaCppEngine().context_tokens(model) == 32768

    def test_more_slots_than_tokens_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="leaves no room"):
            LlamaCppEngine().with_context(_gguf_model(tmp_path), ContextSettings(4, 8))

    def test_without_a_header_the_catalogs_trained_context_is_used(self, tmp_path):
        model = dataclasses.replace(_model(), ctx_size=8192)
        with pytest.raises(ConfigError, match="beyond the 32768"):
            LlamaCppEngine().with_context(model, ContextSettings(ctx_size=65536), 32768)
        assert LlamaCppEngine().with_context(model, ContextSettings(ctx_size=65536)).ctx_size \
            == 65536


class TestKvCacheMemory:
    def test_it_is_read_from_the_gguf_for_the_window_and_type(self, tmp_path):
        engine = LlamaCppEngine()
        assert engine.kv_cache_mib(_gguf_model(tmp_path)) == 1152
        assert engine.kv_cache_mib(_gguf_model(tmp_path, ctx_size=32768)) == 4608
        assert engine.kv_cache_mib(_gguf_model(tmp_path, ctx_size=32768,
                                               kv_cache_type="q8_0")) == 2448

    def test_gemmas_128k_for_each_of_two_slots(self, tmp_path):
        model = _gguf_model(tmp_path, GEMMA4_GGUF, ctx_size=262144, parallel=2)
        assert LlamaCppEngine().kv_cache_mib(model) == 5720
        q8 = dataclasses.replace(model, kv_cache_type="q8_0")
        assert LlamaCppEngine().kv_cache_mib(q8) == 3039

    def test_with_no_file_to_read_it_is_unknown(self, tmp_path):
        assert LlamaCppEngine().kv_cache_mib(_model()) is None
        assert LlamaCppEngine().trained_context(_model()) == 0
        not_gguf = tmp_path / "x.gguf"
        not_gguf.write_bytes(b"nope")
        assert LlamaCppEngine().kv_cache_mib(_model(model=str(not_gguf))) is None


class TestTheBinary:
    """The pinned archives keep ``llama-server`` in different places (checked by listing each
    release archive): the macOS and Linux tarballs in a ``llama-b12977/`` folder, the Windows
    zips at their root as ``llama-server.exe``. The launch runs the one the env holds."""

    @pytest.mark.parametrize("binary_path", ["llama-b12977/llama-server", "llama-server.exe"])
    def test_with_no_operator_binary_it_runs_the_one_the_install_unpacked(self, tmp_path,
                                                                         binary_path):
        unpacked = tmp_path / "env" / binary_path
        unpacked.parent.mkdir(parents=True, exist_ok=True)
        unpacked.write_bytes(b"")
        launch = LlamaCppEngine().launch(_model(), gpu(0), _env(tmp_path, binary_path), 8800)
        assert launch.argv[0] == str(unpacked)

    def test_an_operator_binary_wins(self, tmp_path):
        own = str(tmp_path / "my-llama-server")
        launch = LlamaCppEngine().launch(_model(binary=own), gpu(0), _env(tmp_path), 8800)
        assert launch.argv[0] == own

    def test_no_build_installed_and_no_operator_binary_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="no llama.cpp build"):
            LlamaCppEngine().launch(_model(), gpu(0), _env(tmp_path, ""), 8800)

    @pytest.mark.parametrize("build", LlamaCppEngine.builds,
                             ids=lambda b: f"{b.mode.value}-{b.pattern.os}-{b.pattern.accelerator}")
    def test_each_pin_names_where_its_own_archive_keeps_it(self, build):
        env = Environment(Platform(build.pattern.os, build.pattern.arch, "cpu"),
                          MemoryModel("discrete", 16384))
        [archive] = [step for step in build.plan(env).steps
                     if isinstance(step, BinaryRequirement)]
        if build.pattern.os == "windows":
            assert archive.url.endswith(".zip")
            assert archive.binary_path == "llama-server.exe"
        else:
            assert archive.url.endswith(".tar.gz")
            assert archive.binary_path == "llama-b12977/llama-server"


class TestSlots:
    """llama.cpp batches in ``-np`` slots: the gateway admits that many requests at once."""

    def test_it_batches_in_slots(self):
        assert LlamaCppEngine.batching is Batching.SLOTS

    def test_one_slot_by_default(self):
        assert LlamaCppEngine().sequence_limit(_model()) == 1

    def test_the_models_own_parallel(self):
        model = dataclasses.replace(_model(), parallel=3)
        assert LlamaCppEngine().sequence_limit(model) == 3

    def test_an_np_in_its_extra_args(self):
        assert LlamaCppEngine().sequence_limit(_model(extra_args=["-np", "4"])) == 4

    def test_a_parallel_flag_in_its_server_args(self):
        model = dataclasses.replace(_model(), server_args=("--parallel", "2"))
        assert LlamaCppEngine().sequence_limit(model) == 2
