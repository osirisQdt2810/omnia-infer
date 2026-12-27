"""``MetalMemory``: whole MiB, as MLX counts bytes."""

from __future__ import annotations

import sys
import types

from omnia_infer.engines.worker.runtimes.metal import MetalMemory


def test_it_caps_the_cache_and_says_the_peak(monkeypatch):
    capped = []
    core = types.SimpleNamespace(set_cache_limit=capped.append,
                                 get_peak_memory=lambda: 900 * 1024 * 1024 + 5)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)

    MetalMemory.cap_cache(256)
    assert capped == [256 * 1024 * 1024] and MetalMemory.peak_mib() == 900
