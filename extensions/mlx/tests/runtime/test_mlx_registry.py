"""``REGISTRY``: every op binding and model wiring registers itself, found by discovery, with no
central list."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from omnia_ext_mlx.runtime.registry import discovered  # noqa: E402


def test_discovery_finds_every_optimisation():
    registry = discovered()

    assert {"qmv4", "qwen3.qmv4_mlp"} <= set(registry.ids())
    assert registry.engine == "mlx"


def test_an_op_alone_resolves_to_its_own_binding():
    assert [extension.id for extension in discovered().resolve(("qmv4",), {})] == ["qmv4"]
