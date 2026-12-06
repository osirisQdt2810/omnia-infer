"""One version number for both distributions (§2.1): a mismatch fails the build, not a release."""

from __future__ import annotations

from pathlib import Path

try:  # stdlib from 3.11; this interpreter may be older (CI's 3.10/3.11 legs)
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

import omnia_infer

ROOT = Path(__file__).resolve().parents[1]


def _version(pyproject: Path) -> str:
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def test_the_server_and_the_client_share_one_version_number():
    server_version = _version(ROOT / "pyproject.toml")
    client_version = _version(ROOT / "client" / "pyproject.toml")
    assert server_version == client_version, (
        f"omnia-infer is {server_version!r} but omnia-infer-client is {client_version!r}: "
        "bump both together (§2.1)")
    assert omnia_infer.__version__ == server_version


def test_the_server_depends_on_the_matching_client_version():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"]
    pin = next((d for d in deps if d.startswith("omnia-infer-client")), None)
    assert pin is not None, "pyproject.toml must depend on omnia-infer-client"
    assert pin == f"omnia-infer-client=={omnia_infer.__version__}"


def test_the_client_package_is_importable_and_reports_the_same_version():
    import omnia_infer_client

    assert omnia_infer_client.__version__ == omnia_infer.__version__
