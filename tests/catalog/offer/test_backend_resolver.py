"""``BackendResolver``: catalog order, then ``[backends]``'s operator override (D6)."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.offer.backend_resolver import BackendResolver
from omnia_infer.devices.machine import Environment, MemoryModel, Platform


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
