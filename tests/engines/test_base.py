"""What every engine checks: each option's name and type (``check_options``), and whether it
can serve a mode on a given ``Environment`` (``support``/``requirements``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer import engines
from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import PythonRequirement
from omnia_infer.engines.launch import ServedModel
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog.models import ModeFit, ModelVariant, PinnedAsset
from tests.helpers import lock_python_version


def _model(**options):
    options.setdefault("model", "x")
    return ServedModel(id="m", kind="text", mode="gpu", options=options)


def _env(os="linux", arch="x86_64", accelerator="cuda", glibc="2.35"):
    return Environment(Platform(os, arch, accelerator), MemoryModel("discrete", 32768),
                       glibc=glibc if os == "linux" else None)


class TestConfigIsChecked:
    def test_an_unknown_option_is_refused(self):
        with pytest.raises(ConfigError, match="unknown option"):
            ENGINES.get("vllm")().check_options(_model(max_len=9))

    def test_a_missing_required_option_is_refused(self):
        model = ServedModel(id="m", kind="text", mode="gpu", options={})
        with pytest.raises(ConfigError):
            ENGINES.get("vllm")().check_options(model)

    def test_a_list_option_is_read_as_a_tuple(self):
        options = ENGINES.get("vllm")().check_options(_model(extra_args=["--enforce-eager"]))
        assert options.extra_args == ("--enforce-eager",)

    @pytest.mark.parametrize("options", [
        {"extra_args": "--threads 4"},  # split into characters, it would pass eleven arguments
        {"extra_args": ["--threads", 4]},
        {"max_model_len": "4096"},
        {"max_model_len": 4096.0},
        {"max_model_len": True},
        {"gpu_memory_utilization": "0.5"},
        {"model": 14},
    ])
    def test_an_option_of_the_wrong_type_is_refused(self, options):
        with pytest.raises(ConfigError, match=f"option {next(iter(options))!r} must be"):
            ENGINES.get("vllm")().check_options(_model(**options))

    def test_a_number_below_its_own_least_is_refused(self):
        with pytest.raises(ConfigError, match=r"\(vllm\): kv_cpu_gib must be 0 or more, not -1"):
            ENGINES.get("vllm")().check_options(_model(kv_cpu_gib=-1))
        assert ENGINES.get("vllm")().check_options(_model(kv_cpu_gib=0)).kv_cpu_gib == 0

    def test_a_switch_takes_true_or_false_only(self):
        model = ServedModel(id="m", kind="image", mode="gpu",
                            options={"model": "x", "cpu_offload": "no"})
        with pytest.raises(ConfigError, match="true or false"):
            ENGINES.get("diffusers")().check_options(model)

    def test_a_whole_number_is_a_fine_fraction(self):
        options = ENGINES.get("vllm")().check_options(_model(gpu_memory_utilization=1))
        assert isinstance(options.gpu_memory_utilization, float)


class TestSupport:
    def test_an_engine_with_no_build_here_is_not_supported(self):
        support = ENGINES.get("mlx")().support(Mode.GPU, _env("linux", "x86_64", "cuda"))
        assert support.supported is False and support.reason_code == "no_build"

    def test_an_engine_with_a_matching_build_is_supported(self):
        support = ENGINES.get("vllm")().support(Mode.GPU, _env("linux", "x86_64", "cuda"))
        assert support.supported is True and support.viable is True

    def test_a_build_that_exists_but_is_blocked_names_the_reason(self):
        support = ENGINES.get("llamacpp")().support(Mode.GPU, _env("linux", "x86_64", "cuda"))
        assert support.supported is False and "glibc" in support.reason

    def test_an_operator_binary_waives_the_blocked_build(self):
        env = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768),
                          operator_binaries={"llamacpp": "/opt/llama.cpp/llama-server"})
        support = ENGINES.get("llamacpp")().support(Mode.GPU, env)
        assert support.supported is True

    def test_requirements_is_empty_with_no_matching_build(self):
        plan = ENGINES.get("mlx")().requirements(Mode.GPU, _env("linux", "x86_64", "cuda"))
        assert plan.steps == () and plan.total_mib == 0

    def test_requirements_names_a_real_install_plan(self):
        plan = ENGINES.get("vllm")().requirements(Mode.GPU, _env("linux", "x86_64", "cuda"))
        assert plan.total_mib > 0
        assert plan.describe() == ["a Python interpreter", "the runtime"]


class TestCatalogOptions:
    """``Engine.catalog_options()``: what an engine adds to a catalog model's options on this
    machine. The pool factory names no engine: what one needs, it says here."""

    @staticmethod
    def _asked(name: str, mode: Mode = Mode.CPU, assets=(), **options) -> dict:
        variant = ModelVariant(name, (mode,), assets=assets, options=options,
                               fit={mode: ModeFit(1)})
        return ENGINES.get(name)().catalog_options(variant, mode, Path("/weights/m"))

    def test_an_engine_that_finds_its_weights_itself_adds_nothing(self):
        assert self._asked("piper") == {}

    def test_llamacpp_names_the_local_gguf_and_in_gpu_mode_every_layer(self):
        gguf = (PinnedAsset("http://x/a.gguf", 4, "deadbeef", "a.gguf"),)
        path = str(Path("/weights/m/a.gguf"))
        assert self._asked("llamacpp", assets=gguf) == {"model": path}
        assert self._asked("llamacpp", Mode.GPU, gguf) == {"model": path, "gpu_layers": 999}

    def test_llamacpp_names_no_file_with_none_pinned_or_one_it_fetches_itself(self):
        gguf = (PinnedAsset("http://x/a.gguf", 4, "deadbeef", "a.gguf"),)
        assert self._asked("llamacpp") == {}
        assert self._asked("llamacpp", assets=gguf, hf_repo="some/repo:Q4_K_M") == {}

    def test_faster_whisper_names_the_weights_dir(self):
        assert self._asked("faster_whisper", Mode.GPU) == {"model": "m"}

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_an_hf_resolving_engine_names_the_weights_dir_and_forces_offline(self, engine_name):
        """Unlike faster-whisper's bare folder name (resolved under ``model_cache`` again by
        its own ``launch()``), vLLM/diffusers' ``model`` option doubles as a hand config's real
        HF repo id (§7): a catalog pick's weights must be the full path instead, with
        ``offline`` set so the worker never re-fetches it."""
        assert self._asked(engine_name, Mode.GPU) == {"model": str(Path("/weights/m")),
                                                      "offline": True}


class TestHfHubCacheOnlyForACatalogPick:
    """vLLM/diffusers' own ``HF_HUB_CACHE``: a hand config's HF repo id must keep self-fetching
    into whatever cache (or none) the gateway's own environment already names, never ours and
    never forced offline — only a catalog pick (``offline=True``) gets either."""

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_a_hand_config_sets_no_hf_hub_env_at_all(self, engine_name, tmp_path):
        from omnia_infer.core.devices.base import Device
        from omnia_infer.engines.launch import EngineEnv

        model = ServedModel(id="m", kind="text", mode="gpu", options={"model": "some/repo"})
        env = EngineEnv(tmp_path / "env", tmp_path / "models")
        device = Device(backend="nvidia", index=0, name="nvidia", memory_total_mib=24000)

        launch = ENGINES.get(engine_name)().launch(model, device, env, 9000)

        assert launch.env == {}

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_a_catalog_pick_sets_hf_hub_cache_and_forces_offline(self, engine_name, tmp_path):
        from omnia_infer.core.devices.base import Device
        from omnia_infer.engines.launch import EngineEnv

        model = ServedModel(id="m", kind="text", mode="gpu",
                            options={"model": str(tmp_path / "weights" / "m"), "offline": True})
        env = EngineEnv(tmp_path / "env", tmp_path / "models")
        device = Device(backend="nvidia", index=0, name="nvidia", memory_total_mib=24000)

        launch = ENGINES.get(engine_name)().launch(model, device, env, 9000)

        assert launch.env["HF_HUB_CACHE"] == str(tmp_path / "models" / "huggingface" / "hub")
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"


#: Every lock there is: ``(engine, os, arch, accelerator)``.
LOCKS = [(lock.parts[-3], *lock.stem.split("-"))
         for lock in sorted(Path(engines.__file__).parent.glob("*/backends/*/locks/*.txt"))]


@pytest.mark.parametrize("name, os_name, arch, accelerator", LOCKS)
def test_an_engine_asks_for_the_python_its_lock_was_resolved_for(name, os_name, arch,
                                                                 accelerator):
    """0.6.1's bug: engines that asked for none, or for too many, handed whatever Python the
    server ran on to pip, which exited 1 on packages resolved for another one."""
    mode = Mode.CPU if accelerator == "cpu" else Mode.GPU
    plan = ENGINES.get(name)().requirements(mode, _env(os_name, arch, accelerator))
    asked = next(step for step in plan.steps if isinstance(step, PythonRequirement))
    major, minor = lock_python_version(name, os_name, arch, accelerator)
    assert asked.satisfied_by((major, minor))
    assert not asked.satisfied_by((major, minor + 1))


class TestOffloadIsAnEnginesOwnPromise:
    def test_an_engine_that_says_nothing_keeps_every_weight_on_its_device(self):
        from omnia_infer.engines.launch import ServedModel
        from omnia_infer.engines.stt.backends.faster_whisper.engine import FasterWhisperEngine

        model = ServedModel(id="whisper", kind="stt", mode="gpu", required_mib=1000)
        engine = FasterWhisperEngine()
        assert not engine.can_offload(model)
        with pytest.raises(NotImplementedError):
            engine.offloaded(model, 0.1)


class TestOnlyTextHasAContext:
    @pytest.mark.parametrize("name", ENGINES.names())
    def test_the_kind_s_base_says_so(self, name):
        engine = ENGINES.get(name)
        assert engine.has_context == (engine.kind is Kind.TEXT)

    @pytest.mark.parametrize("name", ENGINES.names())
    def test_no_engine_publishes_its_cache_unasked(self, name):
        model = ServedModel(id="m", kind="text", mode="gpu", max_replicas=2, options={})
        assert not ENGINES.get(name)().publishes_kv_events(model)


class TestBatching:
    """``Engine.batching`` and ``sequence_limit()``: what one replica takes at once (§6.5)."""

    def test_an_engine_does_not_batch_unless_it_says_so(self):
        assert ENGINES.get("piper").batching is Batching.NONE
        assert ENGINES.get("faster_whisper").batching is Batching.NONE

    def test_an_engine_that_does_not_batch_takes_one_request_whatever_parallel_says(self):
        model = ServedModel(id="m", kind="tts", mode="cpu", parallel=4, options={"model": "x"})
        assert ENGINES.get("piper")().sequence_limit(model) == 1
