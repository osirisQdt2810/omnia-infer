"""The whole point of a separate distribution: it imports with nothing but the stdlib.

Run under ``python -I -S`` (isolated, no site) with ``PYTHONPATH`` limited to this package's own
``src/``: a third-party import anywhere in the package would fail this, not merely be unused.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_imports_under_python_dash_i_dash_s_with_only_the_stdlib():
    """``-I`` ignores ``PYTHONPATH`` (and the user site), so the one path this package needs is
    added by hand — the isolation that matters is that NOTHING ELSE is importable alongside it."""
    script = (f"import sys; sys.path.insert(0, {str(SRC)!r}); "
             "import omnia_infer_client; import omnia_infer_client.admin_client")
    done = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr


def test_every_module_avoids_third_party_imports():
    """A static check too: a module that imports a third party lazily (inside a function) would
    still pass the ``-I -S`` run above but is not what this distribution promises."""
    import ast

    stdlib_roots = set(sys.stdlib_module_names) | {"omnia_infer_client", "__future__"}
    offenders = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            else:
                continue
            offenders += [(path, name) for name in names if name not in stdlib_roots]
    assert not offenders, f"third-party imports found: {offenders}"
