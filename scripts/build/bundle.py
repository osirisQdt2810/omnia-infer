"""``KitBuilder``: one release kit per platform, ``omnia-infer-<version>-<os>-<arch>.zip``
(``python -m scripts.ci.native bundles``, release.yml's ``bundles`` job).

    KitError    a member that cannot be had, or that is not its manifest row's
    KitWriter   one zip: its members (stored sorted, at a fixed time) and ``bundle.json``
    KitBuilder  every ``[[bundle]]`` row of a version: omnia-infer's own wheel, each row whose
                ``bundle`` names it (found among the files the modules built, by sha256, or
                fetched from its ``url``), then ``SHA256SUMS`` over the kits

Engine dependencies (the per-engine pip locks) and model weights are never in a kit. Needs the
``omnia_infer`` package importable (the release job installs it).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, ClassVar, Optional, Sequence

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.deps.manifest import Bundled, BundleRow, Manifest

#: ``url -> bytes``: how a member published elsewhere is fetched.
Download = Callable[[str], bytes]


class KitError(RuntimeError):
    """A kit cannot be built as the manifest says."""


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class KitWriter:
    """Writes one kit: ``bundle.json`` first, then every member, sorted by path, each at a fixed
    time with fixed permissions, so a kit's bytes depend on its members alone."""

    #: Every entry's timestamp (zip's earliest).
    DATE: ClassVar[tuple[int, int, int, int, int, int]] = (1980, 1, 1, 0, 0, 0)
    MANIFEST: ClassVar[str] = "bundle.json"

    @classmethod
    def write(cls, path: Path, version: str, platform: str,
              members: Sequence[tuple[str, Path, bool]]) -> Path:
        """``members``: ``(path inside, file, executable)``."""
        listed = sorted(members, key=lambda member: member[0])
        index = {"schema": 1, "name": "omnia-infer", "version": version, "platform": platform,
                 "members": [{"path": inside, "size": file.stat().st_size,
                              "sha256": _digest(file)} for inside, file, _ in listed]}
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as kit:
            kit.writestr(cls._info(cls.MANIFEST, False),
                         json.dumps(index, indent=1, sort_keys=True) + "\n")
            for inside, file, executable in listed:
                kit.writestr(cls._info(inside, executable), file.read_bytes())
        return path

    @classmethod
    def _info(cls, name: str, executable: bool) -> zipfile.ZipInfo:
        info = zipfile.ZipInfo(name, date_time=cls.DATE)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.create_system = 3  # Unix, so the permissions below are read
        info.external_attr = (0o100755 if executable else 0o100644) << 16
        return info


class KitBuilder:
    def __init__(self, manifest: "Manifest", built: Path,
                 download: Optional[Download] = None) -> None:
        """``built``: the folder the modules' ``[release] bundle`` commands wrote into."""
        self._manifest = manifest
        self._built = {_digest(path): path for path in sorted(built.rglob("*"))
                       if path.is_file()}
        self._download = download or self._urlopen

    def rows(self, version: str) -> list["BundleRow"]:
        from omnia_infer.bootstrap.commands.tools.deps.manifest import BundleRow

        rows = [row for row in self._manifest.of_kind(BundleRow) if row.version == version]
        if not rows:
            raise KitError(f"the manifest has no [[bundle]] row at {version}")
        return sorted(rows, key=lambda row: row.id)

    def build(self, version: str, package_wheel: Path, out: Path) -> list[Path]:
        """Every kit of ``version`` into ``out``, then ``out/SHA256SUMS``; the kits' paths.

        Raises:
            KitError: a member cannot be had, or ``package_wheel`` is not at ``version``.
        """
        if not package_wheel.name.startswith(f"omnia_infer-{version}-"):
            raise KitError(f"{package_wheel.name} is not omnia-infer {version}'s wheel")
        kits = []
        with tempfile.TemporaryDirectory() as fetched:
            for row in self.rows(version):
                members = [(f"wheels/{package_wheel.name}", package_wheel, False)]
                members += [(member.path, self.file(member, Path(fetched)),
                             self._executable(member))
                            for member in self._manifest.members(row.id)]
                name = PurePosixPath(row.url).name
                kits.append(KitWriter.write(out / name, version, row.platform, members))
        sums = "".join(f"{_digest(kit)}  {kit.name}\n" for kit in kits)
        (out / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
        return kits

    def file(self, member: "Bundled", fetched: Path) -> Path:
        """``member``'s bytes as its row pins them: built by a module, else fetched (into
        ``fetched``).

        Raises:
            KitError: no module built it and it has no url, or the url gave other bytes.
        """
        found = self._built.get(member.sha256)
        if found is not None and found.stat().st_size == member.size:
            return found
        if not member.url:
            raise KitError(f"{member.ref}: no module's [release] bundle built it (sha256 "
                           f"{member.sha256}): its row is stale, or its module lists no "
                           "bundle command")
        data = self._download(member.url)
        if (len(data), hashlib.sha256(data).hexdigest()) != (member.size, member.sha256):
            raise KitError(f"{member.ref}: {member.url} is not the pinned file")
        path = fetched / member.filename
        path.write_bytes(data)
        return path

    @staticmethod
    def _executable(member: "Bundled") -> bool:
        from omnia_infer.bootstrap.commands.tools.deps.manifest import ArtifactFile

        return isinstance(member, ArtifactFile)

    @staticmethod
    def _urlopen(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - https pins
            return response.read()
