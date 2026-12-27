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


def _page_reader(env, unable=lambda _engine: "") -> str:
    model = ModelCatalog().get("pp-ocrv6-small")
    return BackendResolver(unable=unable).variant(model, Mode.CPU, env).engine


def test_a_page_is_read_by_the_system_s_own_on_a_mac_and_by_the_model_elsewhere(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    assert _page_reader(_mac()) == "apple_vision"
    assert _page_reader(_linux_cuda()) == "rapidocr"


def test_the_next_engine_runs_a_model_where_the_first_was_found_unable(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    assert _page_reader(_mac(), {"apple_vision": "ImportError: no Vision"}.get) == "rapidocr"


def test_what_a_machine_remembers_stops_only_an_engine_that_asks_something_of_the_system():
    asked = []
    resolver = BackendResolver(unable=lambda engine: asked.append(engine) or "it says so")
    assert resolver.variant(_dual_engine_model(), Mode.GPU, _linux_cuda()).engine == "llamacpp"
    assert asked == []


def test_a_mac_reads_with_the_model_where_the_operator_asks_for_it(monkeypatch):
    monkeypatch.setenv("OMNIA_INFER_OCR_READER", "model")
    assert _page_reader(_mac()) == "rapidocr"
