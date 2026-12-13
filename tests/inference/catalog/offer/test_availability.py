"""The §1.5 profiles, built as ``Environment`` fixtures, checked cell by cell against §2.4's
expected table. Changing a pin, a build table or a budget changes this test in the same diff."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.offer import Availability, AvailabilityResolver, BackendResolver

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
