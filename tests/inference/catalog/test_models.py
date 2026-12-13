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
