"""``LoadPatch``: on a tested mlx-lm each loaded model is handed to the swap; on any other
version nothing is patched (mlx-lm faked)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from omnia_ext_mlx.patch.guard import VersionGuard  # noqa: E402
from omnia_ext_mlx.runtime.loader import LoadPatch  # noqa: E402


def _guard(version: str) -> VersionGuard:
    return VersionGuard("mlx-lm", tested=frozenset({"1.0"}), version=lambda package: version)


def test_on_a_tested_mlx_lm_each_loaded_model_is_swapped(fake_mlx_lm):
    seen = []

    assert LoadPatch(lambda model: seen.append(model) or 7, name="t", guard=_guard("1.0")).apply()
    model, tokenizer = fake_mlx_lm.server.load("some/model")

    assert fake_mlx_lm.utils.load is fake_mlx_lm.server.load
    assert seen == [model] and tokenizer == "tokenizer"


def test_an_untested_mlx_lm_serves_stock(fake_mlx_lm, caplog):
    before = fake_mlx_lm.server.load

    assert LoadPatch(lambda model: 0, guard=_guard("0.0.1")).apply() is False

    assert fake_mlx_lm.server.load is before
    assert "0.0.1 is not a version the extension was tested with (1.0)" in caplog.text


def test_a_load_that_returns_its_config_too_is_passed_through(fake_mlx_lm):
    fake_mlx_lm.utils.load = lambda path, **kwargs: ("model", "tokenizer", {"config": 1})
    seen = []

    LoadPatch(lambda model: seen.append(model) or 0, guard=_guard("1.0")).apply()

    assert fake_mlx_lm.server.load("p") == ("model", "tokenizer", {"config": 1})
    assert seen == ["model"]
