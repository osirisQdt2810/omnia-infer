"""Source of others that we compile is what its ``upstream.toml`` says: every file listed with its
sha256, taken from one commit, its licence beside it, and each change of ours named (D55)."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
PINS = sorted((ROOT / "native").glob("*/*/upstream.toml"))


def digest(path: Path) -> str:
    """The sha256 of ``path`` with the line ends it has in the repository."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def differences(pin: Path) -> list[str]:
    about = tomllib.loads(pin.read_text(encoding="utf-8"))
    folder = pin.parent / "upstream"
    found = {path.relative_to(folder).as_posix(): digest(path)
             for path in folder.rglob("*") if path.is_file()}
    listed = about["files"]
    bad = [f"{name}: not in upstream.toml" for name in sorted(found.keys() - listed.keys())]
    bad += [f"{name}: gone" for name in sorted(listed.keys() - found.keys())]
    bad += [f"{name}: is not what upstream.toml records" for name in sorted(found.keys()
            & listed.keys()) if found[name] != listed[name]]
    bad += [f"{name}: changed, and not listed" for name in sorted(about.get("changed", {}).keys()
                                                                  - listed.keys())]
    if not re.fullmatch(r"[0-9a-f]{40}", about["commit"]):
        bad.append(f"commit {about['commit']!r} is not a commit")
    if "LICENSE" not in listed:
        bad.append("the licence is not kept")
    return bad


@pytest.mark.parametrize("pin", PINS, ids=lambda pin: pin.parent.name)
def test_what_we_compile_of_others_is_what_was_pinned(pin):
    assert differences(pin) == []


def test_a_file_edited_added_or_lost_is_reported(tmp_path):
    (tmp_path / "upstream").mkdir()
    for name in ("LICENSE", "edited.rs", "added.rs"):
        (tmp_path / "upstream" / name).write_text(name, encoding="utf-8")
    licence = hashlib.sha256(b"LICENSE").hexdigest()
    pin = tmp_path / "upstream.toml"
    pin.write_text(f'commit = "main"\n[files]\n"LICENSE" = "{licence}"\n"edited.rs" = "0"\n'
                   '"lost.rs" = "0"\n', encoding="utf-8")

    assert differences(pin) == ["added.rs: not in upstream.toml", "lost.rs: gone",
                                "edited.rs: is not what upstream.toml records",
                                "commit 'main' is not a commit"]
