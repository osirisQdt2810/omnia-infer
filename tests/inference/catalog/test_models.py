"""``ModelCatalog``: every built-in model loads, resolves by id and by alias; and
``PinnedAsset.huggingface``'s destination path."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import PinnedAsset


def test_every_entries_model_is_reachable_by_id():
    catalog = ModelCatalog()
    assert catalog.get("qwen3-4b-instruct-2507-q4_k_m").name


def test_an_unknown_id_names_what_is_known():
    with pytest.raises(KeyError, match="whisper-small.en"):
        ModelCatalog().get("not-a-model")


def test_of_kind_filters():
    stt = ModelCatalog().of_kind(Kind.STT)
    assert stt and all(m.kind == Kind.STT for m in stt)


def test_an_alias_resolves_to_its_model():
    from omnia_infer.client.schemas.values import Mode
    from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant

    model = ModelSpec(id="new-id", kind=Kind.TEXT, name="x", licence="MIT",
                      aliases=("old-id",),
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    catalog = ModelCatalog([model])
    assert catalog.get("old-id") is model and catalog.get("new-id") is model


def test_a_hugging_face_asset_goes_to_its_folder_when_given_one():
    plain = PinnedAsset.huggingface("org/repo", "a" * 40, "config.json", 10, "b" * 64)
    apart = PinnedAsset.huggingface("org/repo", "a" * 40, "config.json", 10, "b" * 64,
                                    folder="mlx")

    assert plain.path == "config.json"
    assert apart.path == "mlx/config.json"
    assert apart.url == plain.url == (
        f"https://huggingface.co/org/repo/resolve/{'a' * 40}/config.json")
    assert apart.name == "config.json"


def test_every_variant_s_extensions_name_ops_of_the_kernels_registry():
    """An op a variant turns on (D41) is declared in
    ``extensions/kernels/src/omnia_kernels/ops/<op>/op.toml``: the engine's launcher would refuse
    an unknown one at start-up."""
    import sys
    from pathlib import Path

    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - 3.10 only
        import tomli as tomllib

    ops_root = Path(__file__).resolve().parents[3] / "extensions/kernels/src/omnia_kernels/ops"
    declared = {tomllib.loads(path.read_text(encoding="utf-8"))["op"]["name"]
                for path in ops_root.glob("*/op.toml")}
    named = {(variant.engine, op) for model in ModelCatalog().models()
             for variant in model.variants for op in variant.extensions}

    assert "qmv4" in declared
    assert {op for _, op in named} <= declared
    assert {engine for engine, _ in named} <= {"mlx"}, "only the mlx engine has an extension"


def test_a_variant_s_additional_config_names_optimisations_of_its_own_ops():
    """``additional_config`` is per model (D41): one table per optimisation it names, an op's
    own binding (an op of its ``extensions``) or a model family's wiring
    (``<family>.<what>``), and only with ops to run; the engine's extension resolves the ids
    and warns about unknown ones and unknown keys at its start. Since 1.2 (D45) a speech
    variant may also carry its recogniser's own table, ``stt.<its engine>``, with no ops."""
    for model in ModelCatalog().models():
        for variant in model.variants:
            config = dict(variant.additional_config)
            recogniser = f"stt.{variant.engine}"
            assert all(not key.startswith("stt.") or key == recogniser for key in config), (
                model.id, "a recogniser table names another engine")
            config.pop(recogniser, None)
            assert not config or variant.extensions, (model.id, "options without ops")
            for key, table in config.items():
                assert key in variant.extensions or "." in key, (model.id, key)
                assert isinstance(table, dict), (model.id, key)
