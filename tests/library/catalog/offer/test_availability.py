"""The §1.5 profiles, built as ``Environment`` fixtures, checked cell by cell against §2.4's
expected table. Changing a pin, a build table or a budget changes this test in the same diff.
Since 1.1 a text model's viable is its estimated speed's (D40): the four profiles with their
hardware named, a 64 GB CPU server among them."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.models import (
    ModeFit,
    ModelCost,
    ModelSpec,
    ModelVariant,
    PinnedAsset,
)
from omnia_infer.library.catalog.offer import (
    Availability,
    AvailabilityResolver,
    BackendResolver,
    SpeedEstimator,
)

CATALOG = ModelCatalog()


def mac_m4_16gb():
    return Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))


def win_rtx3060_12gb():
    return Environment(Platform("windows", "x86_64", "cuda"),
                       MemoryModel("discrete", 32768, {"gpu0": 12288}), cuda_driver="12.4")


def linux_a5000x8_glibc235(*, llamacpp_binary: bool = False):
    operator = {"llamacpp": "/opt/llama.cpp/llama-server"} if llamacpp_binary else {}
    return Environment(Platform("linux", "x86_64", "cuda"),
                       MemoryModel("discrete", 196608, {f"gpu{i}": 24564 for i in range(8)}),
                       cuda_driver="12.4", glibc="2.35", shared_gpus=True,
                       operator_binaries=operator)


def _resolve(model_id, mode, env):
    model = CATALOG.get(model_id)
    return AvailabilityResolver(BackendResolver()).resolve(model, mode, env)


@pytest.mark.parametrize("env_factory, model_id, mode, expected", [
    # Mac M4 16 GB: qwen3 both ✓; gemma blocked both modes; whisper ✓ on the GPU (its MLX
    # variant, 0.20), small/medium ✓ CPU, large-v3-turbo blocked on CPU; kokoro ✓ CPU, GPU
    # blocked (not viable).
    (mac_m4_16gb, "qwen3-1.7b-q4_k_m", Mode.CPU, Availability.AVAILABLE),
    (mac_m4_16gb, "qwen3-4b-instruct-2507-q4_k_m", Mode.GPU, Availability.AVAILABLE),
    (mac_m4_16gb, "gemma-4-26b-a4b-it", Mode.CPU, Availability.BLOCKED),
    (mac_m4_16gb, "gemma-4-26b-a4b-it", Mode.GPU, Availability.BLOCKED),
    (mac_m4_16gb, "whisper-small.en", Mode.GPU, Availability.AVAILABLE),
    (mac_m4_16gb, "whisper-medium", Mode.GPU, Availability.AVAILABLE),
    (mac_m4_16gb, "whisper-large-v3-turbo", Mode.GPU, Availability.AVAILABLE),
    (mac_m4_16gb, "whisper-large-v3", Mode.GPU, Availability.AVAILABLE),
    (mac_m4_16gb, "whisper-large-v3-turbo", Mode.CPU, Availability.BLOCKED),
    (mac_m4_16gb, "kokoro-82m", Mode.CPU, Availability.AVAILABLE),
    (mac_m4_16gb, "kokoro-82m", Mode.GPU, Availability.BLOCKED),
    (mac_m4_16gb, "sdxl-turbo", Mode.GPU, Availability.BLOCKED),
    # Windows RTX 3060 12 GB: everything up to large-v3(-turbo) fits on the GPU.
    (win_rtx3060_12gb, "qwen3-4b-instruct-2507-q4_k_m", Mode.GPU, Availability.AVAILABLE),
    (win_rtx3060_12gb, "whisper-large-v3-turbo", Mode.GPU, Availability.AVAILABLE),
    (win_rtx3060_12gb, "kokoro-82m", Mode.GPU, Availability.AVAILABLE),
    (win_rtx3060_12gb, "sdxl-turbo", Mode.GPU, Availability.AVAILABLE),
    # Linux A5000 x8, glibc 2.35: gemma's CUDA build needs 2.38 — blocked without an operator
    # binary (vLLM's qwen2.5-14b still resolves on vLLM instead, so the kind itself is fine).
    (linux_a5000x8_glibc235, "gemma-4-26b-a4b-it", Mode.GPU, Availability.BLOCKED),
    (linux_a5000x8_glibc235, "whisper-large-v3-turbo", Mode.GPU, Availability.AVAILABLE),
    (linux_a5000x8_glibc235, "qwen2.5-14b-instruct", Mode.GPU, Availability.AVAILABLE),
])
def test_expected_table_cell(env_factory, model_id, mode, expected):
    result = _resolve(model_id, mode, env_factory())
    assert result.availability == expected


def test_glibc_236_is_waived_by_an_operator_binary():
    result = _resolve("gemma-4-26b-a4b-it", Mode.GPU,
                      linux_a5000x8_glibc235(llamacpp_binary=True))
    assert result.availability == Availability.AVAILABLE


def test_a_model_with_no_build_anywhere_in_this_mode_is_hidden_not_blocked():
    result = _resolve("all-minilm-l6-v2", Mode.GPU, win_rtx3060_12gb())
    assert result.availability == Availability.NO_BUILD


# --- 1.1: a text model's viable is computed from its estimated speed (D40) -----------------------

def cpu_server_64gb():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 65536),
                       glibc="2.39", cpu_name="x86_64")


def _named(env, names):
    return dataclasses.replace(env, device_names=names,
                               cpu_name="arm" if env.platform.os == "macos" else "x86_64")


PROFILES = {
    "mac": lambda: _named(mac_m4_16gb(), {"apple:0": "Apple M4"}),
    "windows": lambda: _named(win_rtx3060_12gb(), {"gpu0": "NVIDIA GeForce RTX 3060"}),
    "linux": lambda: _named(linux_a5000x8_glibc235(),
                            {f"gpu{i}": "NVIDIA RTX A5000" for i in range(8)}),
    "cpu_server": cpu_server_64gb,
}


def _speedy(model, mode, env):
    return AvailabilityResolver(BackendResolver(), speeds=SpeedEstimator()).resolve(
        model, mode, env)


@pytest.mark.parametrize("profile, model_id, mode, expected", [
    ("mac", "qwen3-4b-instruct-2507-q4_k_m", Mode.GPU, Availability.AVAILABLE),
    ("mac", "qwen3-1.7b-q4_k_m", Mode.CPU, Availability.AVAILABLE),
    ("windows", "qwen3-4b-instruct-2507-q4_k_m", Mode.GPU, Availability.AVAILABLE),
    ("windows", "qwen3-4b-instruct-2507-q4_k_m", Mode.CPU, Availability.AVAILABLE),
    ("linux", "qwen2.5-14b-instruct", Mode.GPU, Availability.AVAILABLE),
    ("cpu_server", "qwen3-4b-instruct-2507-q4_k_m", Mode.CPU, Availability.AVAILABLE),
])
def test_text_models_that_fit_are_fast_enough_on_the_four_profiles(profile, model_id, mode,
                                                                  expected):
    result = _speedy(CATALOG.get(model_id), mode, PROFILES[profile]())
    assert result.availability == expected
    assert result.speed is not None and result.speed.source == "estimated"
    assert result.speed.tokens_per_second >= 5.0


def test_gemma_on_cpu_is_offered_on_a_64_gb_server_and_blocked_for_memory_on_a_16_gb_mac():
    gemma = CATALOG.get("gemma-4-26b-a4b-it")
    server = _speedy(gemma, Mode.CPU, cpu_server_64gb())
    assert server.availability == Availability.AVAILABLE and server.viable
    assert 5.0 <= server.speed.tokens_per_second < 10.0
    mac = _speedy(gemma, Mode.CPU, PROFILES["mac"]())
    assert mac.availability == Availability.BLOCKED
    assert mac.reason_code == "insufficient_memory"


def test_a_14b_model_on_a_40_gb_s_cpu_is_too_slow_and_says_how_slow():
    dense = ModelSpec(id="dense-14b", kind=Kind.TEXT, name="Dense 14B", licence="x",
                      variants=(ModelVariant(
                          engine="llamacpp", modes=(Mode.CPU,),
                          assets=(PinnedAsset("https://example.com/d.gguf", 9_000_000_000,
                                              "0" * 64),),
                          fit={Mode.CPU: ModeFit(11000)},
                          cost=ModelCost(kv_bytes_per_token=196_608, active_params_b=14.7)),))
    result = _speedy(dense, Mode.CPU, cpu_server_64gb())
    assert result.availability == Availability.BLOCKED and not result.viable
    assert result.reason_code == "not_viable"
    assert result.reason == f"too slow here (about {result.speed.tokens_per_second:g} tokens/s)"
    assert result.speed.tokens_per_second < 5.0


@pytest.mark.parametrize("model_id, mode, expected, reason_code", [
    ("kokoro-82m", Mode.GPU, Availability.BLOCKED, "not_viable"),
    ("kokoro-82m", Mode.CPU, Availability.AVAILABLE, ""),
    ("whisper-large-v3-turbo", Mode.CPU, Availability.BLOCKED, "not_viable"),
])
def test_other_kinds_keep_their_static_prior(model_id, mode, expected, reason_code):
    result = _speedy(CATALOG.get(model_id), mode, PROFILES["mac"]())
    assert (result.availability, result.reason_code) == (expected, reason_code)
    assert result.speed is None


def test_a_device_nothing_is_known_about_keeps_the_prior():
    vulkan = Environment(Platform("linux", "x86_64", "vulkan"),
                         MemoryModel("discrete", 32768, {"vulkan:0": None}), glibc="2.39",
                         device_names={"vulkan:0": "Vulkan GPU"})
    result = _speedy(CATALOG.get("qwen3-4b-instruct-2507-q4_k_m"), Mode.GPU, vulkan)
    assert result.speed is None
    assert result.reason_code != "not_viable"


# --- 1.1: vllm-metal, a Mac engine behind the catalog order (D42) --------------------------------

QWEN3_4B = "qwen3-4b-instruct-2507-q4_k_m"


@pytest.mark.parametrize("env_factory", [
    win_rtx3060_12gb, lambda: linux_a5000x8_glibc235(llamacpp_binary=True)])
def test_off_the_mac_vllm_metal_has_no_build_and_the_stock_engine_still_resolves(env_factory):
    env = env_factory()
    metal = next(v for v in CATALOG.get(QWEN3_4B).variants if v.engine == "vllm_metal")
    resolver = BackendResolver({"text.gpu": ("vllm_metal",)})

    assert not any(env.platform.matches(p) for p in metal.platforms)
    assert ENGINES.get("vllm_metal")().support(Mode.GPU, env).reason_code == "no_build"
    assert resolver.variant(CATALOG.get(QWEN3_4B), Mode.GPU, env).engine == "llamacpp"
    result = AvailabilityResolver(resolver).resolve(CATALOG.get(QWEN3_4B), Mode.GPU, env)
    assert result.availability == Availability.AVAILABLE


@pytest.mark.parametrize("engine", ["vllm_metal", "mlx", "llamacpp"])
def test_on_the_mac_backends_select_each_engine(engine):
    resolver = BackendResolver({"text.gpu": (engine,)})
    variant = resolver.variant(CATALOG.get(QWEN3_4B), Mode.GPU, mac_m4_16gb())
    assert variant.engine == engine
    result = AvailabilityResolver(resolver).resolve(CATALOG.get(QWEN3_4B), Mode.GPU,
                                                    mac_m4_16gb())
    assert result.availability == Availability.AVAILABLE


def test_vllm_metal_shares_the_mlx_variant_s_weights():
    variants = {v.engine: v for v in CATALOG.get(QWEN3_4B).variants}
    assert variants["vllm_metal"].assets == variants["mlx"].assets


def test_on_a_mac_older_than_macos_15_backends_fall_back_past_vllm_metal():
    old_mac = dataclasses.replace(mac_m4_16gb(), macos="14.7")
    resolver = BackendResolver({"text.gpu": ("vllm_metal",)})
    assert resolver.variant(CATALOG.get(QWEN3_4B), Mode.GPU, old_mac).engine != "vllm_metal"
    result = AvailabilityResolver(resolver).resolve(CATALOG.get(QWEN3_4B), Mode.GPU, old_mac)
    assert result.availability == Availability.AVAILABLE


def test_the_mac_gpu_default_is_vllm_metal_then_llamacpp_and_the_cpu_stays_llamacpp():
    """D42's measured order: vllm-metal first on a Mac's GPU, llama.cpp the fallback (a Mac
    before macOS 15), MLX last; the CPU mode is llama.cpp's alone."""
    spec = CATALOG.get(QWEN3_4B)
    assert [v.engine for v in spec.variants] == ["vllm_metal", "llamacpp", "mlx"]
    mac = dataclasses.replace(mac_m4_16gb(), macos="15.6")
    assert BackendResolver().variant(spec, Mode.GPU, mac).engine == "vllm_metal"
    assert BackendResolver().variant(spec, Mode.CPU, mac).engine == "llamacpp"
    older = dataclasses.replace(mac, macos="14.7")
    assert BackendResolver().variant(spec, Mode.GPU, older).engine == "llamacpp"
