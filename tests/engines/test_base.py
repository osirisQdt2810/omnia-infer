"""What every engine checks: each option's name and type (``check_options``), and whether it
can serve a mode on a given ``Environment`` (``support``/``requirements``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import ServedModel
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import PythonRequirement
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


class TestWeightsOptions:
    """``Engine.weights_options()``: what each engine needs to find its own weights, with no
    name of any engine known to ``WorkerPoolFactory`` any more."""

    def test_an_engine_with_no_such_option_names_nothing(self):
        variant = ModelVariant("piper", (Mode.CPU,), fit={Mode.CPU: ModeFit(1)})
        assert ENGINES.get("piper")().weights_options(Path("/weights/x"), variant) == {}

    def test_llamacpp_names_the_local_gguf_path(self):
        variant = ModelVariant(
            "llamacpp", (Mode.CPU,),
            assets=(PinnedAsset("http://x/a.gguf", 4, "deadbeef", "a.gguf"),),
            fit={Mode.CPU: ModeFit(1)})
        options = ENGINES.get("llamacpp")().weights_options(Path("/weights/m"), variant)
        assert options == {"model": str(Path("/weights/m/a.gguf"))}

    def test_llamacpp_names_nothing_with_no_pinned_asset(self):
        variant = ModelVariant("llamacpp", (Mode.CPU,), fit={Mode.CPU: ModeFit(1)})
        assert ENGINES.get("llamacpp")().weights_options(Path("/weights/m"), variant) == {}

    def test_faster_whisper_names_the_weights_dir(self):
        variant = ModelVariant("faster_whisper", (Mode.GPU,), fit={Mode.GPU: ModeFit(1)})
        options = ENGINES.get("faster_whisper")().weights_options(Path("/weights/some-model"),
                                                                  variant)
        assert options == {"model": "some-model"}

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_an_hf_resolving_engine_names_the_weights_dir_and_forces_offline(self, engine_name):
        """Unlike faster-whisper's bare folder name (resolved under ``model_cache`` again by
        its own ``launch()``), vLLM/diffusers' ``model`` option doubles as a hand config's real
        HF repo id (§7): a catalog pick's weights must be the full path instead, with
        ``offline`` set so the worker never re-fetches it."""
        variant = ModelVariant(engine_name, (Mode.GPU,), fit={Mode.GPU: ModeFit(1)})
        options = ENGINES.get(engine_name)().weights_options(Path("/weights/some-model"),
                                                             variant)
        assert options == {"model": str(Path("/weights/some-model")), "offline": True}


class TestHfHubCacheOnlyForACatalogPick:
    """vLLM/diffusers' own ``HF_HUB_CACHE``: a hand config's HF repo id must keep self-fetching
    into whatever cache (or none) the gateway's own environment already names, never ours and
    never forced offline — only a catalog pick (``offline=True``) gets either."""

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_a_hand_config_sets_no_hf_hub_env_at_all(self, engine_name, tmp_path):
        from omnia_infer.core.contracts.engine.launch import EngineEnv
        from omnia_infer.core.devices.base import Device

        model = ServedModel(id="m", kind="text", mode="gpu", options={"model": "some/repo"})
        env = EngineEnv(tmp_path / "env", tmp_path / "models")
        device = Device(backend="nvidia", index=0, name="nvidia", memory_total_mib=24000)

        launch = ENGINES.get(engine_name)().launch(model, device, env, 9000)

        assert launch.env == {}

    @pytest.mark.parametrize("engine_name", ["vllm", "diffusers"])
    def test_a_catalog_pick_sets_hf_hub_cache_and_forces_offline(self, engine_name, tmp_path):
        from omnia_infer.core.contracts.engine.launch import EngineEnv
        from omnia_infer.core.devices.base import Device

        model = ServedModel(id="m", kind="text", mode="gpu",
                            options={"model": str(tmp_path / "weights" / "m"), "offline": True})
        env = EngineEnv(tmp_path / "env", tmp_path / "models")
        device = Device(backend="nvidia", index=0, name="nvidia", memory_total_mib=24000)

        launch = ENGINES.get(engine_name)().launch(model, device, env, 9000)

        assert launch.env["HF_HUB_CACHE"] == str(tmp_path / "models" / "huggingface" / "hub")
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"


class TestPythonRequirementMatchesItsLock:
    """0.6.1's bug: vllm/diffusers/faster_whisper/piper/sentence_onnx's checked-in locks are
    each resolved for one exact Python, but the engine declared no ``PythonRequirement`` of its
    own (or, mlx's, too loose an upper bound) — a gateway running any other interpreter handed
    it straight to pip, which exited 1 on packages resolved for a different one.
    ``tests/architecture/test_every_engine_has_locks_for_its_supported_modes.py`` checks the
    same invariant for every engine the §1.5 profiles reach; mlx is not one of them (no profile
    resolves to it), so it is covered here directly."""

    @staticmethod
    def _lock_python(engine: str, os_name: str, arch: str, accelerator: str) -> tuple[int, int]:
        return lock_python_version(engine, os_name, arch, accelerator)

    def test_vllm_requires_its_locks_own_python(self):
        plan = ENGINES.get("vllm")().requirements(Mode.GPU, _env("linux", "x86_64", "cuda"))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("vllm", "linux", "x86_64", "cuda")

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] - 1))
        assert not requirement.satisfied_by((version[0], version[1] + 1))

    @pytest.mark.parametrize("os_name, arch, accelerator", [
        ("linux", "x86_64", "cuda"), ("macos", "arm64", "metal"), ("windows", "x86_64", "cuda"),
    ])
    def test_diffusers_requires_its_locks_own_python(self, os_name, arch, accelerator):
        plan = ENGINES.get("diffusers")().requirements(Mode.GPU, _env(os_name, arch, accelerator))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("diffusers", os_name, arch, accelerator)

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] + 1))

    @pytest.mark.parametrize("mode, os_name, arch, accelerator", [
        (Mode.CPU, "linux", "x86_64", "cpu"), (Mode.CPU, "macos", "arm64", "cpu"),
        (Mode.CPU, "windows", "x86_64", "cpu"),
        (Mode.GPU, "linux", "x86_64", "cuda"), (Mode.GPU, "windows", "x86_64", "cuda"),
    ])
    def test_faster_whisper_requires_its_locks_own_python(self, mode, os_name, arch, accelerator):
        plan = ENGINES.get("faster_whisper")().requirements(mode,
                                                             _env(os_name, arch, accelerator))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("faster_whisper", os_name, arch, accelerator)

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] + 1))

    def test_mlx_requires_its_locks_own_python(self):
        plan = ENGINES.get("mlx")().requirements(Mode.GPU, _env("macos", "arm64", "metal"))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("mlx", "macos", "arm64", "metal")

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] - 1))
        assert not requirement.satisfied_by((version[0], version[1] + 1))

    def test_piper_requires_its_locks_own_python(self):
        plan = ENGINES.get("piper")().requirements(Mode.CPU, _env("linux", "x86_64", "cpu"))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("piper", "linux", "x86_64", "cpu")

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] - 1))
        assert not requirement.satisfied_by((version[0], version[1] + 1))

    def test_sentence_onnx_requires_its_locks_own_python(self):
        plan = ENGINES.get("sentence_onnx")().requirements(Mode.CPU, _env("linux", "x86_64",
                                                                          "cpu"))
        requirement = next(s for s in plan.steps if isinstance(s, PythonRequirement))
        version = self._lock_python("sentence_onnx", "linux", "x86_64", "cpu")

        assert requirement.satisfied_by(version)
        assert not requirement.satisfied_by((version[0], version[1] - 1))
        assert not requirement.satisfied_by((version[0], version[1] + 1))


class TestOffloadIsAnEnginesOwnPromise:
    def test_an_engine_that_says_nothing_keeps_every_weight_on_its_device(self):
        from omnia_infer.core.contracts.engine.launch import ServedModel
        from omnia_infer.engines.stt.backends.faster_whisper.engine import FasterWhisperEngine

        model = ServedModel(id="whisper", kind="stt", mode="gpu", required_mib=1000)
        engine = FasterWhisperEngine()
        assert not engine.can_offload(model)
        with pytest.raises(NotImplementedError):
            engine.offloaded(model, 0.1)


class TestContextKeysAnEngineDoesNotUse:
    """A ``[context]`` key the engine does not use is ignored, never refused: a stale or another
    engine's setting must not stop the gateway (the gateway warns about it at start)."""

    def test_an_engine_with_no_context_settings_ignores_them(self):
        from omnia_infer.core.home import ContextSettings

        settings = ContextSettings(ctx_size=8192, parallel=2, kv_cache_type="q8_0")
        engine = ENGINES.get("mlx")()
        assert engine.unused_context(settings) == ("ctx_size", "parallel", "kv_cache_type")
        assert engine.with_context(_model(), settings) == _model()

    def test_vllm_metal_ignores_a_kv_cache_type_it_has_no_equivalent_for(self):
        from omnia_infer.core.home import ContextSettings

        engine = ENGINES.get("vllm_metal")()
        assert engine.unused_context(ContextSettings(kv_cache_type="q8_0")) == ("kv_cache_type",)
        assert engine.unused_context(ContextSettings(kv_cache_type="f16")) == ()
        model = engine.with_context(_model(), ContextSettings(parallel=2, kv_cache_type="q4_0"))
        assert (model.parallel, model.kv_cache_type) == (2, "")

    @pytest.mark.parametrize("name", ["llamacpp", "vllm"])
    def test_an_engine_that_uses_every_key_ignores_none(self, name):
        from omnia_infer.core.home import ContextSettings

        settings = ContextSettings(ctx_size=8192, parallel=2, kv_cache_type="q8_0")
        assert ENGINES.get(name)().unused_context(settings) == ()

    def test_a_bad_value_for_an_engine_that_uses_it_is_still_an_error(self):
        from omnia_infer.core.home import ContextSettings

        with pytest.raises(ConfigError, match="has no vLLM equivalent"):
            ENGINES.get("vllm")().with_context(_model(), ContextSettings(kv_cache_type="q4_0"))


class TestBatching:
    """``Engine.batching`` and ``sequence_limit()``: what one replica takes at once (§6.5)."""

    def test_an_engine_does_not_batch_unless_it_says_so(self):
        assert ENGINES.get("piper").batching is Batching.NONE
        assert ENGINES.get("faster_whisper").batching is Batching.NONE

    def test_an_engine_that_does_not_batch_takes_one_request_whatever_parallel_says(self):
        model = ServedModel(id="m", kind="tts", mode="cpu", parallel=4, options={"model": "x"})
        assert ENGINES.get("piper")().sequence_limit(model) == 1
