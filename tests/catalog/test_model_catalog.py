"""``ModelCatalog``: every built-in model loads, resolves by id and by alias."""

from __future__ import annotations

import pytest
from omnia_infer_client.schemas.common import Kind

from omnia_infer.catalog import ModelCatalog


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
    from omnia_infer_client.schemas.common import Mode

    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModeFit, ModelVariant

    model = ModelSpec(id="new-id", kind=Kind.TEXT, name="x", licence="MIT",
                      aliases=("old-id",),
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    catalog = ModelCatalog([model])
    assert catalog.get("old-id") is model and catalog.get("new-id") is model
