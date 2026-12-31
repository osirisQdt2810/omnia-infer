"""The same rules for our code outside ``src/omnia_infer`` (E1-E5): ``extensions/omnia_ext`` and the
native parts.

    E1  omnia_infer and omnia_ext never import each other: they meet in a command line
    E2  in omnia_ext, ``kernels/`` imports nothing but itself, the frame (``base.py``,
        ``registry.py``, ``guard.py``) no engine's folder, and no engine's folder another's
    E3  at most five source files beside each other and seven folders deep, as in ``src/``
    E4  an extension an engine names has its folder, with an ``extension.toml`` that names that
        engine and the platforms of its locks
    E5  the Go worker's packages import downwards only: ``gateway`` > ``router`` > ``core``

Each check is a function over a folder; it is run on the real one and on a planted violation.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

from tests.architecture.source_tree import SourceTree

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
EXTENSIONS = ROOT / "extensions" / "omnia_ext"
#: E3: where our code is, outside ``src/``, and what a source file is there.
PLACES: dict[str, str] = {"extensions/omnia_ext": ".py",
                          "native/go/gateway-worker/internal": ".go",
                          "native/rust/kv-keys/src": ".rs",
                          "native/rust/tinyasr/src": ".rs"}
MAX_FILES, MAX_DEPTH = 5, 7
#: What an engine's own name for its extension may import of the frame: all of it.
FRAME = frozenset({"base", "registry", "guard"})
#: E5: the Go worker's folders are named as the Python boxes they mirror, and import down only.
GO_ORDER = ("core", "router", "gateway")


def imported(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return names


# --- E1 ----------------------------------------------------------------------------------------
def crossing(folder: Path, other: str) -> list[str]:
    return [f"{path.relative_to(folder).as_posix()}: imports {name}" for path in
            sorted(folder.rglob("*.py")) for name in sorted(imported(path))
            if name.split(".")[0] == other]


# --- E2 ----------------------------------------------------------------------------------------
def wrong_way(folder: Path) -> list[str]:
    bad = []
    for path in sorted(folder.rglob("*.py")):
        own = path.relative_to(folder).with_suffix("").parts[0]
        allowed = {own} if own == "kernels" else {"kernels", *FRAME} | (set() if own in FRAME
                                                                         else {own})
        used = {name.split(".")[1] for name in imported(path)
                if name.startswith(f"{folder.name}.")}
        bad += [f"{path.relative_to(folder).as_posix()}: {own} imports {name}"
                for name in sorted(used - allowed)]
    return bad


# --- E3 ----------------------------------------------------------------------------------------
def crowded(folder: Path, suffix: str) -> list[str]:
    bad = []
    for place in [folder, *(p for p in sorted(folder.rglob("*")) if p.is_dir())]:
        files = [f.name for f in place.iterdir() if f.suffix == suffix and f.name != "__init__.py"
                 and not f.stem.endswith("_test")]
        where = place.relative_to(folder)
        if len(files) > MAX_FILES:
            bad.append(f"{where.as_posix()}: {len(files)} files (at most {MAX_FILES})")
        if files and len(where.parts) > MAX_DEPTH:
            bad.append(f"{where.as_posix()}: {len(where.parts)} levels deep (at most {MAX_DEPTH})")
    return bad


# --- E4 ----------------------------------------------------------------------------------------
def undescribed(engines, folder: Path) -> list[str]:
    bad = []
    for name, engine in engines:
        extension = getattr(engine, "extension", None)
        if extension is None:
            continue
        listed = folder / extension.name / "extension.toml"
        if not listed.is_file() or not (listed.parent / "__main__.py").is_file():
            bad.append(f"{name}: {extension.name}/ has no extension.toml or __main__.py")
            continue
        about = tomllib.loads(listed.read_text(encoding="utf-8"))
        kind = engine.kind.value
        locks = {lock.stem for lock in (ROOT / "src/omnia_infer/engines" / kind / "backends" / name
                                        / "locks").glob("*.txt")}
        if about["engine"] != name or not set(about["platforms"]) <= locks:
            bad.append(f"{name}: extension.toml names {about['engine']} on {about['platforms']}")
    return bad


# --- E5 ----------------------------------------------------------------------------------------
def go_upwards(folder: Path) -> list[str]:
    bad = []
    for path in sorted(folder.rglob("*.go")):
        own = path.relative_to(folder).parts[0]
        for box in re.findall(r'"[^"]*/internal/(\w+)', path.read_text(encoding="utf-8")):
            if GO_ORDER.index(box) > GO_ORDER.index(own):
                bad.append(f"{path.relative_to(folder).as_posix()}: {own} imports {box}")
    return bad


def test_the_go_worker_imports_downwards_only(tmp_path):
    assert go_upwards(ROOT / "native/go/gateway-worker/internal") == []
    (tmp_path / "core").mkdir()
    (tmp_path / "core/x.go").write_text('import "example.org/internal/router"\n')
    assert go_upwards(tmp_path) == ["core/x.go: core imports router"]


def test_our_code_in_other_engines_and_the_gateway_never_import_each_other():
    assert crossing(SourceTree().root, "omnia_ext") == []
    assert crossing(ROOT / "extensions", "omnia_infer") == []


def test_no_extension_imports_the_wrong_way():
    assert wrong_way(EXTENSIONS) == []


@pytest.mark.parametrize("place", sorted(PLACES))
def test_small_folders_outside_src_too(place):
    assert crowded(ROOT / place, PLACES[place]) == []


def test_every_engine_s_extension_describes_itself():
    from omnia_infer.engines.registry import ENGINES

    assert undescribed(ENGINES.items(), EXTENSIONS) == []


# --- each check fails on a planted violation ---------------------------------------------------
def _planted(tmp_path: Path, files: dict[str, str]) -> Path:
    folder = tmp_path / "omnia_ext"
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_each_check_reports_a_planted_violation(tmp_path):
    folder = _planted(tmp_path, {
        "base.py": "from omnia_ext.mlx.base import X\n",
        "kernels/dispatch.py": "from omnia_ext.registry import Y\n",
        "mlx/base.py": "import omnia_infer.envs\nfrom omnia_ext.vllm.base import Z\n",
        "mlx/fine.py": "from omnia_ext.base import A\nfrom omnia_ext.kernels.base import B\n",
        **{f"many/m{i}.py": "" for i in range(6)}, "a/b/c/d/e/f/g/h/deep.py": ""})

    assert crossing(folder, "omnia_infer") == ["mlx/base.py: imports omnia_infer.envs"]
    assert [line.split(":")[0] for line in wrong_way(folder)] == ["base.py", "kernels/dispatch.py",
                                                                  "mlx/base.py"]
    assert len(crowded(folder, ".py")) == 2
