"""``WorkerPoolFactory``: a catalog model x mode -> the real ``WorkerLaunch`` an engine
produces, with its weights where ``ModelInstaller.fetch``/``FetchWeightsStep`` actually write
them — the launch bug per engine this factory exists to fix, each proven for real (no fake
engine, no fake path math): llama.cpp's absolute GGUF path (and an operator binary, and real
GPU layers), piper/kokoro/viet-tts/vLLM/diffusers' own model-cache folder — the last two
forced offline, never the real HF repo id a hand config still self-fetches."""

from __future__ import annotations

import pytest
from omnia_infer_client.schemas.common import Mode

from omnia_infer.bootstrap.worker_pool_factory import WorkerPoolFactory
from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.devices.device import Device
from omnia_infer.environment import Environment, MemoryModel, Platform
from omnia_infer.install.install_record import InstallRecord


def _env(accelerator: str = "cpu") -> Environment:
    return Environment(Platform("linux", "x86_64", accelerator), MemoryModel("discrete", 32768))


def _factory(tmp_path, env, *, operator_binaries=None):
    return WorkerPoolFactory(_home(tmp_path), InstallRecord(tmp_path / "installed.json"),
                             Environment(env.platform, env.memory, env.cuda_driver, env.glibc,
                                        env.shared_gpus, operator_binaries or {}))


def _home(tmp_path):
    from omnia_infer.home import HomeLayout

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


class TestLlamaCpp:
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
        expected = _home(tmp_path).model_dir("tts", spec.id) / (asset.path or asset.name)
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
        _spec, _variant, launch = _launch(tmp_path, "all-minilm-l6-v2", Mode.CPU)
        assert "embeddings_main" in launch.argv[2]


class TestDiffusers:
    def test_the_weights_dir_is_where_fetch_writes_it_not_a_repo_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "sdxl-turbo", Mode.GPU, env=_env("cuda"))
        expected = str(_home(tmp_path).model_dir("image", spec.id))
        assert launch.argv[launch.argv.index("--model") + 1] == expected

    def test_the_worker_is_forced_offline(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "sdxl-turbo", Mode.GPU, env=_env("cuda"))
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"


class TestVllm:
    def test_the_weights_dir_is_where_fetch_writes_it_not_a_repo_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        expected = str(_home(tmp_path).model_dir("text", spec.id))
        assert launch.argv[2] == expected  # "vllm", "serve", <weights dir>

    def test_the_served_model_name_is_still_the_catalog_id(self, tmp_path):
        spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        assert launch.argv[launch.argv.index("--served-model-name") + 1] == spec.id

    def test_the_worker_is_forced_offline(self, tmp_path):
        _spec, _variant, launch = _launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU,
                                        env=_env("cuda"))
        assert launch.env["HF_HUB_OFFLINE"] == "1"
        assert launch.env["TRANSFORMERS_OFFLINE"] == "1"
