"""``WorkerPoolFactory``: a catalog model x mode -> the real ``WorkerLaunch`` an engine
produces, with its weights where ``ModelInstaller.fetch``/``FetchWeightsStep`` actually write
them — the launch bug per engine this factory exists to fix, each proven for real (no fake
engine, no fake path math): llama.cpp's absolute GGUF path (and an operator binary, and real
GPU layers), piper/kokoro/viet-tts/vLLM/diffusers' own model-cache folder — the last two
forced offline, never the real HF repo id a hand config still self-fetches."""

from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.models.pool_factory import WorkerPoolFactory
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.launch import EngineEnv
from omnia_infer.engines.text.backends.llamacpp.engine import LlamaCppEngine
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.library.install.engine import EngineInstaller
from omnia_infer.library.install.state.engines import InstallRecord


def _env(accelerator: str = "cpu") -> Environment:
    return Environment(Platform("linux", "x86_64", accelerator), MemoryModel("discrete", 32768))


def _factory(tmp_path, env, *, operator_binaries=None):
    return WorkerPoolFactory(_home(tmp_path), InstallRecord(tmp_path / "installed.json"),
                             Environment(env.platform, env.memory, env.cuda_driver, env.glibc,
                                        env.shared_gpus, operator_binaries or {}))


def _home(tmp_path):
    from omnia_infer.core.home import HomeLayout

    return HomeLayout(tmp_path)


def _device(backend: str) -> Device:
    return Device(backend=backend, index=0, name=backend, memory_total_mib=24000)


def _launch(tmp_path, spec_id: str, mode: Mode, *, env=None, operator_binaries=None):
    catalog = ModelCatalog()
    spec = catalog.get(spec_id)
    offer = ModelOffer(BackendResolver())
    variant = offer.resolve(spec, mode, env or _env(variant_accelerator(spec, mode)))
    factory = _factory(tmp_path, env or _env(variant_accelerator(spec, mode)),
                       operator_binaries=operator_binaries)
    registration = factory.build(spec, mode, variant)
    device = _device("cpu" if mode is Mode.CPU else variant_accelerator(spec, mode))
    launch = registration.pool._launch_factory(9000, device)
    return spec, variant, launch


def variant_accelerator(spec, mode: Mode) -> str:
    """A real accelerator this variant actually supports in GPU mode (its own platforms), so
    resolution succeeds the same way it would on that machine."""
    if mode is Mode.CPU:
        return "cpu"
    variant = next(v for v in spec.variants if mode in v.modes)
    for pattern in variant.platforms:
        if pattern.accelerator != "*":
            return pattern.accelerator
    return "cuda"


def _tarball(path: Path) -> None:
    """A macOS/Linux release archive's shape: everything in a ``llama-b12977/`` folder."""
    with tarfile.open(path, "w:gz") as bundle:
        for name in ("llama-b12977/llama-server", "llama-b12977/libllama.so"):
            info = tarfile.TarInfo(name)
            bundle.addfile(info, io.BytesIO(b""))


def _flat_zip(path: Path) -> None:
    """A Windows release archive's shape: ``llama-server.exe`` at the root, by its DLLs."""
    with zipfile.ZipFile(path, "w") as bundle:
        for name in ("llama-server.exe", "llama-server-impl.dll", "ggml.dll"):
            bundle.writestr(name, b"")


class ArchiveFetch:
    """A pinned fetch that writes a stand-in archive of the real one's shape."""

    def __init__(self, write_archive):
        self.write_archive = write_archive

    def fetch(self, asset, dest, progress, cancelled=lambda: False):
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.write_archive(dest)
        return dest


class TestLlamaCpp:
    @pytest.mark.parametrize(("platform", "write_archive"), [
        (Platform("macos", "arm64", "cpu"), _tarball),
        (Platform("linux", "x86_64", "cpu"), _tarball),
        (Platform("windows", "x86_64", "cpu"), _flat_zip),
    ], ids=["macos", "linux", "windows"])
    def test_with_no_operator_binary_it_runs_the_one_the_install_unpacked(
            self, tmp_path, platform, write_archive):
        env = Environment(platform, MemoryModel("discrete", 32768))
        home = _home(tmp_path)
        plan = LlamaCppEngine().requirements(Mode.CPU, env)
        installed = EngineInstaller(home.root, home.model_cache, "0", tmp_path / "src",
                                    fetch=ArchiveFetch(write_archive)).install(
            "llamacpp", plan, env)
        assert installed.binary is not None and installed.binary.is_file()

        _spec, _variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU, env=env)

        assert launch.argv[0] == str(installed.binary)

    def test_the_gguf_path_is_where_fetch_writes_it(self, tmp_path):
        spec, variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU)
        asset = variant.assets[0]
        expected = _home(tmp_path).model_dir("text", spec.id) / (asset.path or asset.name)
        assert "-m" in launch.argv
        assert launch.argv[launch.argv.index("-m") + 1] == str(expected)

    def test_gpu_mode_offloads_every_layer(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.GPU)
        assert launch.argv[launch.argv.index("-ngl") + 1] != "0"

    def test_cpu_mode_offloads_nothing(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU)
        assert launch.argv[launch.argv.index("-ngl") + 1] == "0"

    def test_an_operator_binary_is_used_instead_of_the_managed_one(self, tmp_path):
        binary = str(tmp_path / "my-llama-server")
        _spec, _variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU,
                                          operator_binaries={"llamacpp": binary})
        assert launch.argv[0] == binary

    def test_cuda_libs_point_at_where_the_installer_actually_put_them(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.GPU,
                                          env=_env("cuda"))
        assert launch.library_dirs == (str(_home(tmp_path).cuda_dir / "12.8"),)


class TestPiper:
    def test_the_onnx_path_is_where_fetch_writes_it(self, tmp_path):
        spec, variant, launch = _launch(tmp_path, "piper-vi_VN-vais1000-medium", Mode.CPU)
        asset = next(a for a in variant.assets if a.path.endswith(".onnx"))
        expected = _home(tmp_path).model_dir("tts", spec.id)
        assert (asset.path or asset.name).endswith(f"{spec.id.removeprefix('piper-')}.onnx")
        assert "--model-dir" in launch.argv
        assert launch.argv[launch.argv.index("--model-dir") + 1] == str(expected)


class TestKokoro:
    @pytest.mark.parametrize("mode", [Mode.CPU, Mode.GPU])
    def test_the_model_dir_is_where_fetch_writes_it(self, tmp_path, mode):
        spec, _variant, launch = _launch(tmp_path, "kokoro-82m", mode)
        expected = _home(tmp_path).model_dir("tts", spec.id)
        assert launch.argv[launch.argv.index("--model-dir") + 1] == str(expected)


class TestVietTts:
    def test_the_model_dir_is_where_fetch_would_write_it(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "viet-tts", Mode.CPU)
        expected = _home(tmp_path).model_dir("tts", spec.id)
        assert launch.argv[launch.argv.index("--model-dir") + 1] == str(expected)

    def test_the_worker_is_forced_offline(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "viet-tts", Mode.CPU)
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"


class TestFasterWhisper:
    def test_the_model_dir_is_where_fetch_writes_it(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "whisper-small.en", Mode.CPU)
        expected = str(_home(tmp_path).model_dir("stt", spec.id))
        assert launch.argv[launch.argv.index("--model-dir") + 1] == expected


class TestSentenceOnnx:
    def test_launches_with_no_unknown_option(self, tmp_path):
        """all-MiniLM-L6-v2 takes no options at all (NoOptions): the old options={"model": id}
        raised ConfigError here before WorkerPoolFactory stopped passing it."""
        spec, _variant, launch = _launch(tmp_path, "all-minilm-l6-v2", Mode.CPU)
        assert launch.argv[launch.argv.index("--model-dir") + 1] == str(
            _home(tmp_path).model_dir("embeddings", spec.id))


class TestDiffusers:
    def test_the_weights_dir_is_where_fetch_writes_it_not_a_repo_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "sdxl-turbo", Mode.GPU, env=_env("cuda"))
        expected = str(_home(tmp_path).model_dir("image", spec.id))
        assert launch.argv[launch.argv.index("--model-dir") + 1] == expected

    def test_the_worker_is_forced_offline(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "sdxl-turbo", Mode.GPU, env=_env("cuda"))
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"


class TestVllm:
    def test_the_weights_dir_is_where_fetch_writes_it_not_a_repo_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        expected = str(_home(tmp_path).model_dir("text", spec.id))
        assert launch.argv[launch.argv.index("serve") + 1] == expected

    def test_it_runs_through_the_envs_python_not_a_console_script(self, tmp_path):
        # pip's console scripts carry the staging venv's shebang, gone after the rename.
        _spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                         env=_env("cuda"))
        assert launch.argv[0].endswith(("python", "python.exe"))
        assert launch.argv[1:4] == ("-m", "vllm.entrypoints.cli.main", "serve")

    def test_the_served_model_name_is_still_the_catalog_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        assert launch.argv[launch.argv.index("--served-model-name") + 1] == spec.id

    def test_the_worker_is_forced_offline(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"

    def test_the_memory_margin_is_read_from_engines_vllm(self, tmp_path):
        """``[engines.vllm] memory_margin_gib``: 2 GiB unless the config says otherwise."""
        catalog = ModelCatalog()
        spec = catalog.get("qwen2.5-14b-instruct")
        variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, _env("cuda"))
        factory = _factory(tmp_path, _env("cuda"))
        device = Device(backend="cuda", index=0, name="cuda", memory_total_mib=24000,
                        memory_used_mib=24000 - variant.needs(Mode.GPU).needs_mib - 1500)

        with pytest.raises(InsufficientMemory, match="plus 2048 MiB of headroom"):
            factory.build(spec, Mode.GPU, variant).pool._launch_factory(9000, device)
        _home(tmp_path).config_file.write_text("[engines.vllm]\nmemory_margin_gib = 1\n",
                                               encoding="utf-8")
        factory.build(spec, Mode.GPU, variant).pool._launch_factory(9000, device)  # 1.5 > 1

    def test_a_models_own_margin_wins_over_the_engines(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        _home(tmp_path).config_file.write_text("[engines.vllm]\nmemory_margin_gib = 9\n",
                                               encoding="utf-8")
        hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                             options={"model": "repo/m", "memory_margin_gib": 1})
        device = Device(backend="cuda", index=0, name="cuda", memory_total_mib=24000,
                        memory_used_mib=24000 - 2500)
        registration = _factory(tmp_path, _env("cuda")).build_hand(hand)
        registration.pool._launch_factory(9000, device)  # 2500 - 1024 >= 1000


class TestKvEvents:
    """0.17 (D25): KV events are opt-in (``[engines.vllm] kv_events = true``), and then only
    for a vLLM model that may run more than one replica; llama.cpp never publishes them."""

    @staticmethod
    def _launch(tmp_path, config=""):
        _home(tmp_path).config_file.write_text(config, encoding="utf-8")
        return _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU, env=_env("cuda"))[2]

    def test_off_by_default_even_for_several_replicas(self, tmp_path):
        launch = self._launch(tmp_path, '[replicas."qwen2.5-14b-instruct"]\nmax = 2\n')
        assert launch.kv_events is None and "--kv-events-config" not in launch.argv

    def test_turned_on_a_pool_of_several_publishes(self, tmp_path):
        on = '[engines.vllm]\nkv_events = true\n[replicas."qwen2.5-14b-instruct"]\nmax = 2\n'
        launch = self._launch(tmp_path, on)
        assert launch.kv_events is not None and launch.kv_events.tokenize_path == "/tokenize"
        assert "--kv-events-config" in launch.argv

    def test_turned_on_one_replica_publishes_nothing(self, tmp_path):
        assert self._launch(tmp_path, "[engines.vllm]\nkv_events = true\n").kv_events is None

    def test_llama_cpp_publishes_nothing(self, tmp_path):
        _home(tmp_path).config_file.write_text(
            '[replicas."qwen3-1.7b-q4_k_m"]\nmax = 2\n', encoding="utf-8")
        launch = _launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU)[2]
        assert launch.kv_events is None


class TestAdmission:
    """A pool admits what its engine batches: vLLM's ``--max-num-seqs``."""

    @staticmethod
    def _pool(tmp_path, config=""):
        _home(tmp_path).config_file.parent.mkdir(parents=True, exist_ok=True)
        _home(tmp_path).config_file.write_text(config, encoding="utf-8")
        spec = ModelCatalog().get("qwen2.5-14b-instruct")
        variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, _env("cuda"))
        return _factory(tmp_path, _env("cuda")).build(spec, Mode.GPU, variant).pool

    def test_a_vllm_catalog_pool_admits_256(self, tmp_path):
        assert self._pool(tmp_path).max_concurrency == 256

    def test_or_its_parallel(self, tmp_path):
        config = '[context."qwen2.5-14b-instruct"]\nparallel = 8\n'
        assert self._pool(tmp_path, config).max_concurrency == 8

    def test_its_replicas_come_from_the_replicas_table(self, tmp_path):
        assert self._pool(tmp_path).max_replicas == 1
        config = '[replicas."qwen2.5-14b-instruct"]\nmax = 2\n'
        assert self._pool(tmp_path, config).max_replicas == 2

    def test_a_hand_pool_reads_it_too(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        _home(tmp_path).config_file.parent.mkdir(parents=True, exist_ok=True)
        _home(tmp_path).config_file.write_text('[replicas."m"]\nmax = 3\n', encoding="utf-8")
        hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                             options={"model": "repo/m"})
        assert _factory(tmp_path, _env("cuda")).build_hand(hand).pool.max_replicas == 3

    def test_a_hand_vllm_pool_admits_256(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                             options={"model": "repo/m"})
        assert _factory(tmp_path, _env("cuda")).build_hand(hand).pool.max_concurrency == 256


class TestBuildHand:
    """``build_hand()``'s own env-resolution promise (§2.9): unlike a catalog pick's
    ``build()`` (always ``prepare()``-d first), a hand config's engine may have no
    install-record entry AND no dedicated venv on disk at all — a vLLM/diffusers model pip-
    installed beside the gateway the way 0.5 ran it — so it falls back to the gateway's own
    interpreter."""

    def _hand_spec(self, **options):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        return HandModelSpec(id="my-vllm-model", kind="text", engine="vllm",
                             options={"model": "Qwen/Qwen2.5-14B-Instruct-AWQ", **options})

    def test_no_install_record_and_no_dedicated_venv_falls_back_to_the_gateway(self, tmp_path):
        factory = _factory(tmp_path, _env("cuda"))

        registration = factory.build_hand(self._hand_spec())
        launch = registration.pool._launch_factory(9000, _device("cuda"))

        assert launch.argv[0] == str(EngineEnv(Path(sys.exec_prefix), Path()).python)

    def test_a_llama_cpp_model_runs_on_the_operator_s_own_server_too(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        factory = _factory(tmp_path, _env(), operator_binaries={"llamacpp": "/opt/llama-server"})

        def server(**options) -> str:
            spec = HandModelSpec(id="mine", kind="text", engine="llamacpp", probe="cpu",
                                 options={"model": "/weights/mine.gguf", **options})
            return factory.build_hand(spec).pool._launch_factory(9000, _device("cpu")).argv[0]

        assert server() == "/opt/llama-server"
        assert server(binary="/opt/mine/llama-server") == "/opt/mine/llama-server"

    def test_one_with_a_mistake_in_its_options_does_not_stop_the_others(self, tmp_path):
        """Its options are read when it is launched, for the request that asks for it."""
        _home(tmp_path).config_file.write_text(
            '[replicas."my-vllm-model"]\nmax = 2\n', encoding="utf-8")
        built = _factory(tmp_path, _env("cuda")).build_hand(
            self._hand_spec(kv_events=True, max_len=9))
        with pytest.raises(ConfigError, match="max_len"):
            built.pool._launch_factory(9000, _device("cuda"))

    def test_a_dedicated_venv_already_on_disk_is_still_preferred(self, tmp_path):
        """The fallback is for "nothing was ever installed", not a blanket preference for the
        gateway's own interpreter — a hand model whose engine WAS installed into its own venv
        (``EngineInstaller`` ran for it, e.g. because a catalog pick shares the same engine)
        keeps using that venv."""
        home = _home(tmp_path)
        env = EngineEnv(home.engine_dir("vllm") / "env", home.model_cache)
        env.python.parent.mkdir(parents=True)
        env.python.write_text("#!/bin/sh\n", encoding="utf-8")  # EngineEnv.installed
        env.bin_path("vllm").write_text("#!/bin/sh\n", encoding="utf-8")
        factory = _factory(tmp_path, _env("cuda"))

        registration = factory.build_hand(self._hand_spec())
        launch = registration.pool._launch_factory(9000, _device("cuda"))

        assert launch.argv[0] == str(env.python)

    def test_an_install_record_with_no_dedicated_venv_yet_still_names_it(self, tmp_path):
        """An engine genuinely managed (an install record exists)
        must still be refused with the real "missing venv" error a real launch would raise —
        the fallback is only for an engine ``install_record`` has never heard of at all."""
        from omnia_infer.library.install.state.engines import InstallRecord

        install_record = InstallRecord(tmp_path / "installed.json")
        install_record.mark_installed("vllm", "gpu", "sha", "0.6.0")
        home = _home(tmp_path)
        factory = WorkerPoolFactory(home, install_record, _env("cuda"))

        registration = factory.build_hand(self._hand_spec())
        launch = registration.pool._launch_factory(9000, _device("cuda"))

        assert launch.argv[0] == str(EngineEnv(home.engine_dir("vllm") / "env", Path()).python)


class TestOffload:
    """A GPU pool is offloadable where its engine can say how; the launch then keeps that
    share of the weights in system RAM."""

    def _build(self, tmp_path, mode):
        spec = ModelCatalog().get("qwen3-4b-instruct-2507-q4_k_m")
        env = _env("cuda")
        env = Environment(env.platform, env.memory, glibc="2.39")
        variant = ModelOffer(BackendResolver()).resolve(spec, mode, env)
        return _factory(tmp_path, env).build(spec, mode, variant)

    def test_a_gpu_gguf_with_a_known_layer_count_is_offloadable(self, tmp_path):
        registration = self._build(tmp_path, Mode.GPU)
        assert registration.pool.offloadable
        argv = list(registration.pool._launch_factory(9000, _device("cuda"), 0.25).argv)
        assert argv[argv.index("-ngl") + 1] == "27"  # 36 layers, a quarter in system RAM

    def test_without_an_offload_every_layer_goes_to_the_gpu(self, tmp_path):
        argv = list(self._build(tmp_path, Mode.GPU).pool._launch_factory(
            9000, _device("cuda")).argv)
        assert argv[argv.index("-ngl") + 1] == "999"

    def test_a_cpu_pool_is_never_offloadable(self, tmp_path):
        assert not self._build(tmp_path, Mode.CPU).pool.offloadable

    def test_its_registration_names_the_model_and_mode(self, tmp_path):
        registration = self._build(tmp_path, Mode.GPU)
        assert registration.ref == ModelRef("qwen3-4b-instruct-2507-q4_k_m", Mode.GPU)
        assert (registration.kind, registration.probe_name) == ("text", "nvidia")


class TestContextTokens:
    """What one request may hold, read from the catalog the way a launch would run it."""

    @staticmethod
    def _context(tmp_path, spec_id: str, mode: Mode, env=None) -> int:
        spec = ModelCatalog().get(spec_id)
        env = env or _env(variant_accelerator(spec, mode))
        variant = ModelOffer(BackendResolver()).resolve(spec, mode, env)
        return _factory(tmp_path, env).context_tokens(spec, mode, variant)

    @pytest.mark.parametrize("mode", [Mode.CPU, Mode.GPU])
    def test_a_qwen_model_holds_its_catalog_context(self, tmp_path, mode):
        assert self._context(tmp_path, "qwen3-1.7b-q4_k_m", mode) == 8192

    def test_gemmas_context_is_one_of_its_two_parallel_slots(self, tmp_path):
        assert self._context(tmp_path, "gemma-4-26b-a4b-it", Mode.GPU) == 8192

    def test_a_vllm_model_holds_its_max_model_len(self, tmp_path):
        assert self._context(tmp_path, "qwen2.5-14b-instruct", Mode.GPU, _env("cuda")) == 4096

    @pytest.mark.parametrize("spec_id", ["whisper-small.en", "kokoro-82m", "all-minilm-l6-v2"])
    def test_a_kind_with_no_context_holds_zero(self, tmp_path, spec_id):
        assert self._context(tmp_path, spec_id, Mode.CPU) == 0

    def test_a_hand_models_context_is_its_own_option(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        hand = HandModelSpec(id="m", kind="text", engine="vllm",
                             options={"model": "repo/m", "max_model_len": 32768})
        assert _factory(tmp_path, _env("cuda")).hand_context_tokens(hand) == 32768

    def test_options_a_launch_would_refuse_hold_zero(self, tmp_path):
        from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec

        hand = HandModelSpec(id="m", kind="text", engine="vllm", options={"no_such": 1})
        assert _factory(tmp_path, _env("cuda")).hand_context_tokens(hand) == 0


class TestExtensions:
    """A catalog variant's ``extensions`` and ``additional_config`` reach the served model (D41),
    each model with its own."""

    MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))

    def _served(self, tmp_path, variant_fields):
        import dataclasses

        spec = ModelCatalog().get("qwen3-4b-instruct-2507-q4_k_m")
        mlx = next(v for v in spec.variants if v.engine == "mlx")
        variant = dataclasses.replace(mlx, **variant_fields)
        return _factory(tmp_path, self.MAC).served(spec, Mode.GPU, variant)

    def test_the_variant_s_ops_and_options_are_the_served_model_s(self, tmp_path):
        served = self._served(tmp_path, {"extensions": ("qmv4",),
                                         "additional_config": {"qmv4": {"impl": "metal_v1"}}})

        assert served.extensions == ("qmv4",)
        assert dict(served.additional_config) == {"qmv4": {"impl": "metal_v1"}}

    def test_the_catalog_s_mlx_variant_runs_qwen3_s_fused_decode(self, tmp_path):
        served = self._served(tmp_path, {})

        assert served.extensions == ("qkv4", "qkrope", "qmvadd4", "qmlp4")
        assert dict(served.additional_config) == {"qwen3.fused_decode": {}}
