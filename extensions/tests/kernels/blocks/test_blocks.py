"""``kernels/blocks/``: a block's first line names the operations that use it, no more and no
fewer; a block with a single user belongs in that operation's own folder."""

from __future__ import annotations

import re
from pathlib import Path

import omnia_ext.kernels
import pytest

KERNELS = Path(omnia_ext.kernels.__file__).resolve().parent
OPS, BLOCKS = KERNELS / "ops", KERNELS / "blocks"
#: ``metal/quantization/four_bit.h``, ``metal/threading/parallel_rows.py``, ...
HELD = sorted(path.relative_to(BLOCKS) for path in BLOCKS.rglob("*")
              if path.suffix in (".h", ".py") and path.name != "__init__.py")


def _said(block: Path) -> set[str]:
    first = (BLOCKS / block).read_text(encoding="utf-8").splitlines()[0]
    named = re.match(r'(?://|""")\s*Used by: ([\w, ]+)\.', first)
    assert named, f"{block}: its first line does not say who uses it"
    return set(named[1].split(", "))


def _users(block: Path) -> set[str]:
    """The operations whose Python files name ``block``: a header by its path under its chip's
    folder, a module by its import."""
    named = f'"{Path(*block.parts[1:]).as_posix()}"' if block.suffix == ".h" else ".".join(
        ("omnia_ext.kernels.blocks", *block.with_suffix("").parts))
    return {path.relative_to(OPS).parts[0] for path in OPS.rglob("*.py")
            if named in path.read_text(encoding="utf-8")}


@pytest.mark.parametrize("block", HELD, ids=lambda block: block.as_posix())
def test_a_block_names_its_users(block):
    assert _said(block) == _users(block)


@pytest.mark.parametrize("block", HELD, ids=lambda block: block.as_posix())
def test_a_block_has_more_than_one_user(block):
    assert len(_users(block)) > 1, "the folder of its one user is its place"


def test_every_block_a_kernel_names_is_there():
    named = {name for path in OPS.glob("*/metal/*.py")
             for name in re.findall(r'"(\w+/\w+\.h)"', path.read_text(encoding="utf-8"))}
    assert named == {Path(*block.parts[1:]).as_posix() for block in HELD if block.suffix == ".h"}
