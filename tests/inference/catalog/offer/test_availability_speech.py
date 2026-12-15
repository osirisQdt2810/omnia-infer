"""The 1.2 speech models through the resolver (D45, D46): what fits a 16 GB and an 8 GB Mac,
what is too slow, and where the new engines have no build. The rule is unchanged
(``AvailabilityResolver``): over the memory budget is ``insufficient_memory``, ``viable=False``
is ``not_viable``, and no build for the platform is ``NO_BUILD``."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.inference.catalog.offer import (
    Availability,
    AvailabilityResolver,
    BackendResolver,
)

CATALOG = ModelCatalog()
NEW = ("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3", "distil-whisper-large-v3",
       "distil-whisper-medium.en", "distil-whisper-small.en", "moonshine-tiny",
       "moonshine-base", "wav2vec2-phonemes-large", "wav2vec2-phonemes-base")


def mac(ram_mib: int) -> Environment:
    return Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", ram_mib))


def linux_cpu() -> Environment:
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 16384))


def windows_cuda() -> Environment:
    return Environment(Platform("windows", "x86_64", "cuda"),
                       MemoryModel("discrete", 32768, {"gpu0": 12288}), cuda_driver="12.4")


def _resolve(model, mode, env):
    return AvailabilityResolver(BackendResolver()).resolve(model, mode, env)


def _synthetic(needs_mib: int) -> ModelSpec:
    """A speech model the size of one that must never be offered on the machine at hand."""
    variant = ModelVariant(engine="sherpa_onnx", modes=(Mode.CPU,),
                           fit={Mode.CPU: ModeFit(needs_mib)})
    return ModelSpec(id=f"synthetic-{needs_mib}", kind=Kind.STT, name="x", licence="MIT",
                     variants=(variant,))


@pytest.mark.parametrize("ram_mib, needs_mib", [(8192, 4500), (16384, 8700)])
def test_a_model_over_half_a_mac_s_memory_is_blocked(ram_mib, needs_mib):
    """8 GB gives one model 4096 MiB, 16 GB 8192 (half of RAM): a 4.5 GB model is refused on
    the first and a Canary-Qwen-sized 8.7 GB one on the second."""
    result = _resolve(_synthetic(needs_mib), Mode.CPU, mac(ram_mib))
    assert (result.availability, result.reason_code) == (Availability.BLOCKED,
                                                         "insufficient_memory")


@pytest.mark.parametrize("ram_mib", [8192, 16384])
@pytest.mark.parametrize("model_id", NEW)
def test_every_new_variant_is_offered_on_a_mac_unless_marked_too_slow(model_id, ram_mib):
    spec = CATALOG.get(model_id)
    for mode in sorted({m for v in spec.variants for m in v.modes}, key=lambda m: m.value):
        result = _resolve(spec, mode, mac(ram_mib))
        if (model_id, mode) == ("distil-whisper-small.en", Mode.GPU):
            # No MLX conversion of it exists: on a Mac it runs on the CPU only.
            assert result.availability is Availability.NO_BUILD
        elif (model_id, mode) == ("distil-whisper-large-v3", Mode.CPU):
            assert (result.availability, result.reason_code) == (Availability.BLOCKED,
                                                                 "not_viable")
            assert result.reason == "too slow on a processor"
        else:
            assert result.availability is Availability.AVAILABLE, (model_id, mode, result)
            assert result.needs_mib <= ram_mib // 2


@pytest.mark.parametrize("model_id, mode, env", [
    ("parakeet-tdt-0.6b-v2", Mode.GPU, linux_cpu()),
    ("parakeet-tdt-0.6b-v2", Mode.GPU, windows_cuda()),
    ("parakeet-tdt-0.6b-v3", Mode.CPU, linux_cpu()),
    ("moonshine-base", Mode.CPU, windows_cuda()),
    ("wav2vec2-phonemes-large", Mode.CPU, linux_cpu()),
])
def test_the_new_engines_have_no_build_off_a_mac_yet(model_id, mode, env):
    assert _resolve(CATALOG.get(model_id), mode, env).availability is Availability.NO_BUILD


def test_distil_whisper_runs_everywhere_faster_whisper_does():
    result = _resolve(CATALOG.get("distil-whisper-small.en"), Mode.CPU, linux_cpu())
    assert result.availability is Availability.AVAILABLE
    assert _resolve(CATALOG.get("distil-whisper-large-v3"), Mode.GPU,
                    windows_cuda()).availability is Availability.AVAILABLE
