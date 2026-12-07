"""Client rules (C1-C3): ``client/`` is the API contract Omnia vendors into Anki's interpreter,
which has none of the gateway's dependencies. Omnia copies exactly ``omnia_infer/__init__.py`` and
``omnia_infer/client/``, so those files may import only the stdlib and ``omnia_infer.client``:

- C1: no third-party import, wherever the statement sits;
- C2: from ``omnia_infer``, only ``omnia_infer.client`` — the client never imports the gateway
  (the gateway's layers may all import the client: ``test_layers.py``);
- C3: that copy, alone, imports under ``python -I -S``.

Every check is run once on the real tree and once on a synthetic tree with a planted violation,
which it must report.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.architecture.source_tree import SOURCE, SourceTree, root_name, stdlib, synthetic_tree

TREE = SourceTree()
#: The one name from ``omnia_infer`` these files may import.
CLIENT = f"{root_name()}.client"


def _vendored(module) -> bool:
    return module.rel.as_posix() == "__init__.py" or module.parts[0] == "client"


def _is_client(target: str) -> bool:
    return target == CLIENT or target.startswith(CLIENT + ".")


# --- C1 ----------------------------------------------------------------------------------------
def third_party_imports(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: imports {imp.targets[0]}, which is neither the stdlib nor the client"
            for m in filter(_vendored, tree.modules) for imp in m.imports
            if imp.top != root_name() and not stdlib(imp.top)]


# --- C2 ----------------------------------------------------------------------------------------
def gateway_imports(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: imports {imp.targets[0]} from the gateway"
            for m in filter(_vendored, tree.modules) for imp in m.imports
            if imp.top == root_name() and not _is_client(imp.targets[0])]


# --- C3 ----------------------------------------------------------------------------------------
def isolated_import_failure(source: Path, tmp_path: Path) -> str:
    """Copy only ``__init__.py`` and ``client/`` of ``source`` (an ``omnia_infer`` root), then
    import every module of that copy under ``python -I -S``: the stderr of a failure, or ``""``.

    ``-I`` ignores ``PYTHONPATH`` and the user site and ``-S`` the site-packages (so not even the
    editable install is visible): the copy's own folder is the one path added, by hand."""
    vendor = tmp_path / "vendor"
    package = vendor / root_name()
    package.mkdir(parents=True)
    shutil.copy2(source / "__init__.py", package / "__init__.py")
    shutil.copytree(source / "client", package / "client",
                    ignore=shutil.ignore_patterns("__pycache__"))
    copy = SourceTree(package)
    names = sorted(m.dotted for m in copy.modules if _vendored(m))
    script = (f"import importlib, sys; sys.path.insert(0, {str(vendor)!r})\n"
              f"for name in {names!r}:\n"
              f"    module = importlib.import_module(name)\n"
              f"    assert module.__file__.startswith({str(package)!r}), module.__file__\n")
    done = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True,
                          text=True, timeout=60, cwd=tmp_path)
    return "" if done.returncode == 0 else done.stdout + done.stderr


CHECKS = {"C1": third_party_imports, "C2": gateway_imports}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_client_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_the_client_imports_alone_under_python_dash_i_dash_s(tmp_path):
    assert isolated_import_failure(SOURCE, tmp_path) == ""


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "C1": {"__init__.py": "import os\n", "client/__init__.py": "",
           "client/a.py": "def f():\n    import httpx\n",
           "client/b.py": "from fastapi import FastAPI\n",
           "core/__init__.py": "", "core/c.py": "import httpx\n"},
    "C2": {"__init__.py": "from omnia_infer.core import x\n", "client/__init__.py": "",
           "client/a.py": "from omnia_infer.client.b import y\n",
           "client/b.py": "from typing import TYPE_CHECKING\n"
                          "if TYPE_CHECKING:\n"
                          "    from omnia_infer.server.api import app\n",
           "core/__init__.py": ""},
}
_EXPECTED_HITS = {"C1": 2, "C2": 2}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_client_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)


@pytest.mark.parametrize("planted", ["import fastapi\n", "from omnia_infer.core import x\n"])
def test_the_isolated_import_fails_on_a_planted_violation(planted, tmp_path):
    source = synthetic_tree(tmp_path / "src", {
        "__init__.py": "", "client/__init__.py": "", "client/a.py": planted,
        "core/__init__.py": "x = 1\n"}).root
    assert isolated_import_failure(source, tmp_path / "run") != ""
