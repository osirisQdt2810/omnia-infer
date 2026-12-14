"""``omnia_infer.envs``: knobs read lazily at every access; an unset or malformed value is the
default and never raises; stdlib only, so every layer may import it."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from omnia_infer import envs


def test_a_knob_is_read_at_every_access(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_KV_KEYS", raising=False)
    assert envs.OMNIA_INFER_KV_KEYS == "auto"
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "rust")
    assert envs.OMNIA_INFER_KV_KEYS == "rust"
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", " Python ")
    assert envs.OMNIA_INFER_KV_KEYS == "python"


@pytest.mark.parametrize("value", ["", "native", "1", "rust,python"])
def test_a_malformed_value_is_the_default(monkeypatch, value):
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", value)
    assert envs.OMNIA_INFER_KV_KEYS == "auto"


def test_an_unknown_name_is_an_attribute_error_and_dir_lists_the_knobs():
    with pytest.raises(AttributeError):
        envs.OMNIA_INFER_NOT_A_KNOB  # noqa: B018
    assert "OMNIA_INFER_KV_KEYS" in dir(envs)


def test_it_imports_only_the_stdlib():
    tree = ast.parse(Path(envs.__file__).read_text(encoding="utf-8"))
    names = {alias.name.split(".")[0] for node in ast.walk(tree)
             if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree)
              if isinstance(node, ast.ImportFrom) and node.module}
    assert names <= set(sys.stdlib_module_names) | {"__future__"}
