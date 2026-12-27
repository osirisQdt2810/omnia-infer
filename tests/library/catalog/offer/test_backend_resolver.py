"""``BackendResolver``: catalog order, then ``[backends]``'s operator override (D6)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.library.catalog.offer.backend_resolver import BackendResolver


def _linux_cuda():
    return Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 196608,
                                                                        {"gpu0": 24000}))


def _dual_engine_model():
    return ModelSpec(
        id="qwen2.5-14b-instruct", kind=Kind.TEXT, name="x", licence="Apache-2.0",
        variants=(
            ModelVariant("llamacpp", (Mode.GPU,), fit={Mode.GPU: ModeFit(15000)}),
            ModelVariant("vllm", (Mode.GPU,), fit={Mode.GPU: ModeFit(15000)}),
        ))


def test_the_catalogs_own_order_wins_with_no_override():
    variant = BackendResolver().variant(_dual_engine_model(), Mode.GPU, _linux_cuda())
    assert variant.engine == "llamacpp"


def test_an_operator_override_flips_the_order():
    resolver = BackendResolver({"text.gpu": ("vllm", "llamacpp")})
    variant = resolver.variant(_dual_engine_model(), Mode.GPU, _linux_cuda())
    assert variant.engine == "vllm"


def test_no_matching_engine_resolves_to_none():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("mlx", (Mode.GPU,), fit={Mode.GPU: ModeFit(1)}),))
    assert BackendResolver().variant(model, Mode.GPU, _linux_cuda()) is None


def test_a_mode_the_variant_does_not_serve_is_skipped():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("vllm", (Mode.GPU,),
                                             fit={Mode.GPU: ModeFit(1)}),))
    assert BackendResolver().variant(model, Mode.CPU, _linux_cuda()) is None


def _mac():
    return Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))


def test_whisper_on_the_mac_gpu_resolves_to_mlx_whisper_and_its_cpu_to_faster_whisper():
    medium = ModelCatalog().get("whisper-medium")
    assert BackendResolver().variant(medium, Mode.GPU, _mac()).engine == "mlx_whisper"
    assert BackendResolver().variant(medium, Mode.CPU, _mac()).engine == "faster_whisper"


def test_whisper_on_cuda_stays_faster_whisper_even_when_mlx_whisper_is_asked_first():
    medium = ModelCatalog().get("whisper-medium")
    resolver = BackendResolver({"stt.gpu": ("mlx_whisper", "faster_whisper")})
    assert BackendResolver().variant(medium, Mode.GPU, _linux_cuda()).engine == "faster_whisper"
    assert resolver.variant(medium, Mode.GPU, _linux_cuda()).engine == "faster_whisper"
