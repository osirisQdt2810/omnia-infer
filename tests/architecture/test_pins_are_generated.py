"""The checked-in generated modules equal ``PinsRenderer.render(manifest)`` (D39): a pin is
changed in ``deploy/deps/manifest.toml``, never in a generated file."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer

ROOT = Path(__file__).resolve().parents[2]
RENDERED = PinsRenderer().render(Manifest.read(ROOT / Manifest.DEFAULT_PATH))


@pytest.mark.parametrize("path", sorted(RENDERED))
def test_a_generated_module_equals_its_render(path):
    current = (ROOT / path).read_text(encoding="utf-8")

    assert current == RENDERED[path], (
        f"{path} differs from deploy/deps/manifest.toml: change the manifest, then run "
        "`omnia-infer deps generate` (a generated file is never edited by hand)")


def test_every_generated_module_says_so():
    """In its docstring (a module), or its first line (the Rust toolchain file)."""
    assert all("omnia-infer deps generate" in (text.split('"""')[1] if path.endswith(".py")
                                               else text.splitlines()[0])
               for path, text in RENDERED.items())
