"""The three models review flagged as fetching weights at inference time instead of pick time
(sdxl-turbo, qwen2.5-14b-instruct, viet-tts): each must carry real ``PinnedAsset``s now, not an
empty ``assets`` tuple a fixed ``options["model"]`` used to paper over."""

from __future__ import annotations

import re

import pytest

from omnia_infer.inference.catalog import ModelCatalog

_SHA256 = re.compile(r"[0-9a-f]{64}")

CATALOG = ModelCatalog()


@pytest.mark.parametrize("model_id", ["sdxl-turbo", "qwen2.5-14b-instruct", "viet-tts"])
def test_every_variant_carries_pinned_assets(model_id):
    spec = CATALOG.get(model_id)
    for variant in spec.variants:
        assert variant.assets, f"{model_id} ({variant.engine}) has no pinned assets"
        for asset in variant.assets:
            assert asset.size > 0, f"{model_id}: {asset.name} has no size"
            assert _SHA256.fullmatch(asset.sha256), f"{model_id}: {asset.name} has no sha256"


@pytest.mark.parametrize("model_id", ["sdxl-turbo", "qwen2.5-14b-instruct"])
def test_no_fixed_hf_repo_id_overrides_the_fetched_weights_dir(model_id):
    """A fixed ``options["model"]`` would ``setdefault``-block ``weights_options()`` from ever
    pointing the engine at what ``FetchWeightsStep`` actually wrote (the bug this fixes)."""
    spec = CATALOG.get(model_id)
    for variant in spec.variants:
        assert "model" not in variant.options
