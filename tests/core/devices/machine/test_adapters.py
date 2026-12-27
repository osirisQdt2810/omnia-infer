"""Windows' display adapters, found with or without their driver."""

from __future__ import annotations

import omnia_infer.core.devices.machine.adapters as mod
from omnia_infer.core.devices.machine.adapters import DisplayAdapters


def test_names_are_matched_case_aside(monkeypatch):
    monkeypatch.setattr(DisplayAdapters, "_names", ("NVIDIA GeForce RTX 4060",))
    assert DisplayAdapters.any("nvidia") and not DisplayAdapters.any("radeon")


def test_windows_is_asked_once_and_nothing_else_is_asked(monkeypatch):
    asked = []
    monkeypatch.setattr(DisplayAdapters, "_names", None)
    monkeypatch.setattr(DisplayAdapters, "_ask", staticmethod(lambda: asked.append(1) or ("GPU",)))
    monkeypatch.setattr(mod, "os", type("os", (), {"name": "nt"}))
    assert DisplayAdapters.names() == ("GPU",) and DisplayAdapters.names() == ("GPU",)
    assert asked == [1]
    monkeypatch.setattr(DisplayAdapters, "_names", None)
    monkeypatch.setattr(mod, "os", type("os", (), {"name": "posix"}))
    assert DisplayAdapters.names() == () and asked == [1]
