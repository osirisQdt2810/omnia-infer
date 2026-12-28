"""A name that is gone is no name of today's, and what to use instead exists."""

from __future__ import annotations

import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.retired import RETIRED

CATALOG = ModelCatalog()


@pytest.mark.parametrize("name", RETIRED)
def test_what_is_gone_is_gone_and_its_successor_is_there(name):
    assert name not in ENGINES.names()
    with pytest.raises(KeyError, match="is gone since"):
        CATALOG.get(name)
    assert any(model.id in RETIRED[name] for model in CATALOG.models())
