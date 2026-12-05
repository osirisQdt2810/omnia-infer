"""Each operating system gets the tree that can hold its processes."""

from __future__ import annotations

import types

import pytest

from omnia_infer.engines.process import ProcessEngine
from omnia_infer.engines.process.trees import PosixProcessGroup, ProcessTree, WindowsJob
from omnia_infer.engines.process.trees import tree as tree_module


@pytest.mark.parametrize("name, expected", [("nt", WindowsJob), ("posix", PosixProcessGroup)])
def test_the_platform_picks_the_tree(monkeypatch, name, expected):
    monkeypatch.setattr(tree_module, "os", types.SimpleNamespace(name=name))
    assert ProcessTree.for_platform() is expected


def test_engines_launch_through_this_platforms_tree():
    assert ProcessEngine.process_tree is ProcessTree.for_platform()
