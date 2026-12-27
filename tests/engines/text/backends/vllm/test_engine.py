"""vLLM's ``--gpu-memory-utilization``: never more than the chosen device has free right now.

The catalog's 0.9 asks a 24 GiB card for ~21 GiB; on a shared card with ~14.6 GiB free, vLLM
refused to start. The share is now derived at launch from the device the placement probe chose,
and a device without the room the model needs is refused before vLLM is ever started. The margin
it leaves is ``memory_margin_gib`` (2 GiB by default; ``[engines.vllm]`` or the model's own
options).

An operator's ``[context."<id>"]`` maps onto ``--max-model-len``, ``--max-num-seqs`` and
``--kv-cache-dtype``.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ContextSettings
from omnia_infer.engines.base import Batching
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.text.backends.vllm.engine import DEFAULT_MAX_NUM_SEQS, VllmEngine
from omnia_infer.engines.text.backends.vllm.options import MARGIN_GIB
from tests.helpers import fake_probe, gpu

TOTAL = 24564
MARGIN_MIB = int(MARGIN_GIB * 1024)


def _model(required_mib=15000, **options):
    return ServedModel(id="qwen", kind="text", mode="gpu", required_mib=required_mib,
                       options={"model": "/weights/qwen", **options})


def _picked(used_mib):
    """The device a real placement would hand the engine: the probe's own pick."""
    probe = fake_probe([gpu(3, used=used_mib, total=TOTAL)])
    probe.exclusive = True
    return probe.pick(0)


def _utilization(launch) -> float:
    argv = list(launch.argv)
    return float(argv[argv.index("--gpu-memory-utilization") + 1])


def _launch(tmp_path, model, device):
    return VllmEngine().launch(model, device, EngineEnv(tmp_path / "env", tmp_path / "m"), 9000)


def test_a_card_with_room_keeps_the_configured_share(tmp_path):
    assert _utilization(_launch(tmp_path, _model(), _picked(used_mib=10))) == 0.9


def test_a_shared_card_gets_what_it_has_free_less_the_margin(tmp_path):
    free = 14950  # ~14.6 GiB free: 0.9 of the card (~21.6 GiB) would never start
    device = _picked(used_mib=TOTAL - free)
    utilization = _utilization(_launch(tmp_path, _model(required_mib=12000), device))

    assert utilization < 0.9
    assert utilization * TOTAL <= free - MARGIN_MIB
    assert utilization * TOTAL > free - MARGIN_MIB - TOTAL / 1000  # rounded down, not lost


def test_a_lower_configured_share_is_kept(tmp_path):
    model = _model(required_mib=1000, gpu_memory_utilization=0.3)
    assert _utilization(_launch(tmp_path, model, _picked(used_mib=TOTAL - 14950))) == 0.3


def test_too_little_free_for_the_models_own_need_is_refused_before_starting(tmp_path):
    device = _picked(used_mib=TOTAL - 15500)  # 15500 free: room by placement, not with margin
    with pytest.raises(InsufficientMemory, match="needs 15000 MiB") as raised:
        _launch(tmp_path, _model(required_mib=15000), device)
    assert raised.value.reason_code == "insufficient_memory"


def test_a_device_whose_memory_is_unknown_keeps_the_configured_share(tmp_path):
    device = gpu(0, used=0, total=0, backend="vulkan")
    assert _utilization(_launch(tmp_path, _model(), device)) == 0.9


def test_the_default_margin_is_two_gib():
    assert MARGIN_MIB == 2048


def test_a_configured_margin_is_what_is_left_free(tmp_path):
    free = 14950
    device = _picked(used_mib=TOTAL - free)
    model = _model(required_mib=12000, memory_margin_gib=0.5)
    utilization = _utilization(_launch(tmp_path, model, device))

    assert utilization * TOTAL <= free - 512
    assert utilization * TOTAL > free - 512 - TOTAL / 1000


def test_a_larger_margin_refuses_what_the_default_would_start(tmp_path):
    device = _picked(used_mib=TOTAL - 15500)
    _launch(tmp_path, _model(required_mib=13000), device)  # 15500 - 2048 >= 13000
    with pytest.raises(InsufficientMemory, match="plus 3072 MiB of headroom"):
        _launch(tmp_path, _model(required_mib=13000, memory_margin_gib=3), device)


def test_a_negative_margin_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="memory_margin_gib"):
        _launch(tmp_path, _model(memory_margin_gib=-1), _picked(used_mib=10))


def test_an_offloaded_model_keeps_its_share_in_ram_and_needs_less_of_the_card(tmp_path):
    engine = VllmEngine()
    assert engine.can_offload(_model())
    offloaded = engine.offloaded(_model(required_mib=16000), 0.2)
    assert offloaded.required_mib == 12800
    assert offloaded.options["cpu_offload_gb"] == pytest.approx(3.2)
    argv = list(_launch(tmp_path, offloaded, _picked(1000)).argv)
    assert argv[argv.index("--cpu-offload-gb") + 1] == "3.2"


def test_without_an_offload_no_cpu_offload_flag_is_passed(tmp_path):
    assert "--cpu-offload-gb" not in _launch(tmp_path, _model(), _picked(1000)).argv


def test_the_context_is_max_model_len_whole():
    assert VllmEngine().context_tokens(_model()) == 4096
    assert VllmEngine().context_tokens(_model(max_model_len=16384)) == 16384


class TestContextSettings:
    """``[context."<id>"]`` on vLLM: ``ctx_size`` is ``--max-model-len``, ``parallel``
    ``--max-num-seqs``, ``q8_0`` ``--kv-cache-dtype fp8``; ``q4_0`` has no equivalent."""

    @staticmethod
    def _argv(tmp_path, settings):
        model = VllmEngine().with_context(_model(), settings, 32768)
        return list(_launch(tmp_path, model, _picked(used_mib=10)).argv), model

    def test_the_command_line_carries_the_window_the_sequences_and_fp8(self, tmp_path):
        argv, model = self._argv(tmp_path, ContextSettings(16384, 4, "q8_0"))
        assert argv[argv.index("--max-model-len") + 1] == "16384"
        assert argv[argv.index("--max-num-seqs") + 1] == "4"
        assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
        assert VllmEngine().context_tokens(model) == 16384

    def test_f16_and_nothing_set_leave_vllms_own_defaults(self, tmp_path):
        argv, _model_ = self._argv(tmp_path, ContextSettings(kv_cache_type="f16"))
        assert argv[argv.index("--max-model-len") + 1] == "4096"
        assert "--kv-cache-dtype" not in argv
        assert argv[argv.index("--max-num-seqs") + 1] == "256"

    def test_q4_0_is_a_config_error(self):
        with pytest.raises(ConfigError, match="no vLLM equivalent"):
            VllmEngine().with_context(_model(), ContextSettings(kv_cache_type="q4_0"))

    def test_beyond_the_catalogs_trained_context_is_a_config_error(self):
        with pytest.raises(ConfigError, match="65536 tokens, beyond the 32768"):
            VllmEngine().with_context(_model(), ContextSettings(ctx_size=65536), 32768)

    def test_its_kv_cache_is_left_to_the_catalogs_figure(self):
        assert VllmEngine().kv_cache_mib(_model()) is None


class TestContinuousBatching:
    """vLLM batches continuously up to ``--max-num-seqs``, always passed, so the gateway admits
    exactly what the engine batches."""

    def test_it_batches_continuously(self):
        assert VllmEngine.batching is Batching.CONTINUOUS

    def test_256_by_default(self):
        assert DEFAULT_MAX_NUM_SEQS == 256
        assert VllmEngine().sequence_limit(_model()) == 256

    def test_parallel_wins(self):
        model = dataclasses.replace(_model(extra_args=["--max-num-seqs", "64"]), parallel=8)
        assert VllmEngine().sequence_limit(model) == 8

    def test_then_the_one_in_its_extra_args(self, tmp_path):
        model = _model(extra_args=["--max-num-seqs", "64"])
        assert VllmEngine().sequence_limit(model) == 64
        argv = list(_launch(tmp_path, model, _picked(used_mib=10)).argv)
        assert argv[argv.index("--max-num-seqs") + 1] == "64"

    def test_the_equals_form_is_read_too(self, tmp_path):
        model = _model(extra_args=["--max-num-seqs=48"])
        assert VllmEngine().sequence_limit(model) == 48
        argv = list(_launch(tmp_path, model, _picked(used_mib=10)).argv)
        assert argv[argv.index("--max-num-seqs") + 1] == "48"

    def test_the_last_one_wins_as_in_vllm(self):
        model = _model(extra_args=["--max-num-seqs", "16", "--max-num-seqs=32"])
        assert VllmEngine().sequence_limit(model) == 32

    @pytest.mark.parametrize("extra", [["--max-num-seqs"], ["--max-num-seqs=many"]])
    def test_a_value_it_cannot_read_leaves_the_default(self, extra):
        assert VllmEngine().sequence_limit(_model(extra_args=extra)) == DEFAULT_MAX_NUM_SEQS


class TestWhatItHolds:
    """``WorkerLaunch.device_mib``: vLLM preallocates its share of the whole card."""

    def test_a_free_card_holds_the_configured_share(self, tmp_path):
        launch = _launch(tmp_path, _model(), _picked(used_mib=10))
        assert launch.device_mib == math.ceil(0.9 * TOTAL)

    def test_a_half_used_card_holds_the_reduced_share(self, tmp_path):
        launch = _launch(tmp_path, _model(required_mib=8000), _picked(used_mib=TOTAL // 2))
        assert launch.device_mib == math.ceil(_utilization(launch) * TOTAL)
        assert launch.device_mib < TOTAL // 2

    def test_unknown_memory_leaves_the_declared_need(self, tmp_path):
        launch = _launch(tmp_path, _model(), gpu(0, used=0, total=0, backend="vulkan"))
        assert launch.device_mib == 0


def _several(**options) -> ServedModel:
    """A model that may run as two replicas."""
    return dataclasses.replace(_model(**options), max_replicas=2)


class TestKvEvents:
    """0.17 (D25): ``kv_events`` turns on its prefix cache, cached tokens in each usage, and
    its KV events on a loopback port of their own; off, the command line is 0.16's."""

    def test_off_the_command_line_and_the_launch_are_unchanged(self, tmp_path):
        launch = _launch(tmp_path, _model(), _picked(1000))
        assert launch.kv_events is None
        assert not any(arg.startswith("--kv-events") or arg.startswith("--enable-prefix")
                       or arg == "--enable-prompt-tokens-details" for arg in launch.argv)
        assert list(launch.argv[3:9]) == ["serve", "/weights/qwen", "--host", "127.0.0.1",
                                          "--port", "9000"]

    def test_on_it_publishes_to_a_loopback_port_and_says_where(self, tmp_path, monkeypatch):
        import json

        from omnia_infer.core.contracts.kv.source import EngineKvEvents
        from omnia_infer.core.process.loopback_port import LoopbackPort

        asked = []
        monkeypatch.setattr(LoopbackPort, "any_free",
                            staticmethod(lambda *, besides=(): asked.append(besides) or 41874))
        launch = _launch(tmp_path, _several(kv_events=True), _picked(1000))
        assert launch.kv_events == EngineKvEvents("tcp://127.0.0.1:41874", "vllm", "",
                                                  "/tokenize")
        assert asked == [(9000,)]  # never its own serving port
        argv = list(launch.argv)
        flags = argv[argv.index("--enable-prefix-caching"):argv.index("--kv-events-config") + 2]
        assert flags[:2] == ["--enable-prefix-caching", "--enable-prompt-tokens-details"]
        assert json.loads(flags[3]) == {"enable_kv_cache_events": True, "publisher": "zmq",
                                        "endpoint": "tcp://127.0.0.1:41874", "topic": ""}

    def test_it_publishes_only_where_a_router_has_a_choice(self, tmp_path):
        assert VllmEngine().publishes_kv_events(_several(kv_events=True))
        assert not VllmEngine().publishes_kv_events(_several())
        alone = _model(kv_events=True)
        assert not VllmEngine().publishes_kv_events(alone)
        assert _launch(tmp_path, alone, _picked(1000)).kv_events is None

    def test_the_routing_process_cuts_its_prompts_unless_told_not_to(self):
        engine = VllmEngine()
        assert engine.local_tokenizer(_several(kv_events=True)) == "/weights/qwen"
        assert engine.local_tokenizer(_several(local_tokenizer=False)) == ""

    def test_local_tokenizer_is_taken_and_changes_no_launch(self, tmp_path, monkeypatch):
        """0.19 (D31): ``local_tokenizer`` (true unless written false) is the routing process's
        choice: the engine's command line is the same either way."""
        from omnia_infer.core.process.loopback_port import LoopbackPort

        monkeypatch.setattr(LoopbackPort, "any_free", staticmethod(lambda *, besides=(): 41874))
        on = _launch(tmp_path, _several(kv_events=True), _picked(1000))
        off = _launch(tmp_path, _several(kv_events=True, local_tokenizer=False), _picked(1000))
        assert on.argv == off.argv and on.kv_events == off.kv_events is not None


class TestCpuTier:
    """0.17: ``kv_cpu_gib`` gives its KV cache a CPU tier (vLLM's native offloading), and the
    launch says the host RAM it takes."""

    def test_off_by_default(self, tmp_path):
        launch = _launch(tmp_path, _model(), _picked(1000))
        assert launch.host_mib == 0 and "--kv-offloading-size" not in launch.argv

    def test_on_it_offloads_and_says_its_ram(self, tmp_path):
        launch = _launch(tmp_path, _model(kv_cpu_gib=4.5), _picked(1000))
        argv = list(launch.argv)
        assert argv[argv.index("--kv-offloading-size") + 1] == "4.5"
        assert argv[argv.index("--kv-offloading-backend") + 1] == "native"
        assert launch.host_mib == 4608

    def test_a_negative_size_is_a_config_error(self):
        with pytest.raises(ConfigError):
            VllmEngine().check_options(_model(kv_cpu_gib=-1))
