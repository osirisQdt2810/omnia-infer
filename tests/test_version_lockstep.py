"""One version number, in one place (§2.1): ``omnia_infer/__init__.py``. The distribution reads
it from there, and the client (``omnia_infer.client``, which ships inside the package) has none
of its own — a second copy is how two numbers drift apart."""

from __future__ import annotations

from pathlib import Path

try:  # stdlib from 3.11; this interpreter may be older (CI's 3.10/3.11 legs)
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

import omnia_infer

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_distribution_reads_its_version_from_the_package():
    assert "version" not in PROJECT["project"]
    assert PROJECT["project"]["dynamic"] == ["version"]
    assert PROJECT["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "omnia_infer.__version__"}


def test_only_the_package_root_sets_a_version():
    source = Path(omnia_infer.__file__).resolve().parent
    setters = sorted(p.relative_to(source).as_posix() for p in source.rglob("*.py")
                     if "__version__ =" in p.read_text(encoding="utf-8"))
    assert setters == ["__init__.py"]


def test_the_client_is_no_separate_distribution():
    """0.7.0 folded ``omnia-infer-client`` into this package: nothing depends on it any more."""
    assert not any(dep.startswith("omnia-infer-client")
                   for dep in PROJECT["project"]["dependencies"])
