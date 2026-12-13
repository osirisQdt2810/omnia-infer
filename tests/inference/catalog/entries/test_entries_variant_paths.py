"""Across every model, two variants never write different files to one path in the model's
folder (0.20: faster-whisper's and MLX's Whisper files both hold a ``config.json``)."""

from __future__ import annotations

import pytest

from omnia_infer.inference.catalog import ModelCatalog

CATALOG = ModelCatalog()


@pytest.mark.parametrize("spec", CATALOG.models(), ids=lambda s: s.id)
def test_no_two_variants_collide_on_a_path(spec):
    written: dict[str, tuple[str, str]] = {}
    for variant in spec.variants:
        for asset in variant.assets:
            where = asset.path or asset.name
            if where in written:
                engine, sha256 = written[where]
                assert sha256 == asset.sha256, (
                    f"{spec.id}: {variant.engine} and {engine} both write {where}")
            written[where] = (variant.engine, asset.sha256)
