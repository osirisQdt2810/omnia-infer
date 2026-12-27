"""``deploy/deps/manifest.toml``, read and validated strictly: every pin omnia-infer takes from
outside, each with what uses it (``used_by``, D39).

    ManifestError   a manifest that does not parse or breaks the schema (a ConfigError)
    Entry           the base of every row: its kind, id, ``used_by`` and ``ref``
    ToolRow         ``[[tool]]``: a build-time toolchain and its version (uv)
    LockRow         ``[[lock]]``: one engine x target's pip roots, compiled into its lock file
    PinnedFile      a URL, a size and a sha256: the core of the five kinds below
    PythonBuild     ``[[python]]``: one python-build-standalone archive
    BinaryArchive   ``[[binary]]``: an upstream binary archive (a llama.cpp build)
    Bundled         a pinned file of ours that may ship in a release kit (``bundle``, ``path``)
    WheelFile       ``[[wheel]]``: an upstream wheel used as an archive (cuBLAS), or one of ours
    ArtifactFile    ``[[artifact]]``: a binary we build and release at the tag
    BundleRow       ``[[bundle]]``: one platform's release kit, the zip our wheels and binaries
                    ship in (a member names it in its ``bundle``, with its ``path`` inside)
    SourceTarball   ``[[source]]``: a source tarball fetched at build time
    WeightsFile     one file of a ``[[weights]]`` row
    WeightsRow      ``[[weights]]``: one model variant's files, at one revision
    Manifest        every row, by kind, by reference and by name

Platforms are spelled ``<os>-<arch>[-<accelerator>]`` (``macos-arm64-metal``; no accelerator
means the CPU), the keys of ``scripts/deps/lock_engines.py``'s targets.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import sys
from pathlib import Path, PurePosixPath
from typing import ClassVar, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.builds.requirements import engine_folder

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]

_SHA256 = re.compile(r"[0-9a-f]{64}")
_OSES = ("macos", "windows", "linux")
_ARCHES = ("arm64", "x86_64")
_ACCELERATORS = ("cpu", "metal", "cuda", "rocm", "vulkan")
#: What a ``used_by`` reference may name: ``engine:<registry name>``, ``model:<catalog id>``,
#: ``module:<dotted path>``, ``test:<repository path>``, ``ci:<pr-pipeline job>``.
REFERENCE_KINDS = ("engine", "model", "module", "test", "ci")


class ManifestError(ConfigError):
    """The manifest does not parse, or a row breaks the schema; the message names the row."""


def split_platform(key: str) -> tuple[str, str, str]:
    """``macos-arm64-metal`` as ``("macos", "arm64", "metal")``; ``linux-x86_64`` is the CPU.

    Raises:
        ManifestError: an OS, architecture or accelerator outside the vocabulary.
    """
    parts = key.split("-")
    if len(parts) == 2:
        parts.append("cpu")
    if (len(parts) != 3 or parts[0] not in _OSES or parts[1] not in _ARCHES
            or parts[2] not in _ACCELERATORS):
        raise ManifestError(f"{key!r} is not a platform (<os>-<arch>[-<accelerator>], os in "
                            f"{_OSES}, arch in {_ARCHES}, accelerator in {_ACCELERATORS})")
    return parts[0], parts[1], parts[2]


def _require_sha256(value: str, what: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ManifestError(f"{what} {value!r} is not a sha256 (64 lowercase hex digits)")


def _require_references(references: tuple[str, ...], what: str = "used_by") -> None:
    for reference in references:
        kind, _, target = reference.partition(":")
        if kind not in REFERENCE_KINDS or not target:
            raise ManifestError(f"{what}: {reference!r} is not <kind>:<name> with a kind in "
                                f"{REFERENCE_KINDS}")


def _require_size(value: int, what: str) -> None:
    if value <= 0:
        raise ManifestError(f"{what} must be a byte count above 0, not {value}")


def _require_member_path(path: str) -> None:
    """A path inside a bundle: relative, ``/``-separated, never leaving the bundle."""
    parts = PurePosixPath(path).parts
    if not parts or path.startswith("/") or "\\" in path or ".." in parts or ":" in parts[0]:
        raise ManifestError(f"path {path!r} is not a relative path inside the bundle")


@dataclasses.dataclass(frozen=True)
class Entry:
    """A manifest row: what every kind has in common."""

    #: The table it is read from (``"lock"`` for ``[[lock]]``).
    kind: ClassVar[str] = ""
    # Every kind also has an ``id`` (unique in the manifest) and ``used_by`` (the references
    # ``deps impact`` follows): fields of each kind, or a property of it (``LockRow.id``).

    @property
    def ref(self) -> str:
        """``<kind>:<id>``, how ``deps show`` and the impact name one entry."""
        return f"{self.kind}:{self.id}"


@dataclasses.dataclass(frozen=True)
class ToolRow(Entry):
    kind: ClassVar[str] = "tool"
    id: str
    version: str
    used_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_references(self.used_by)


@dataclasses.dataclass(frozen=True)
class LockRow(Entry):
    kind: ClassVar[str] = "lock"
    engine: str
    #: ``macos-arm64-metal``: a key of ``scripts/deps/lock_engines.py``'s targets.
    target: str
    #: The Python the lock is compiled for (``"3.13"``).
    python: str
    roots: tuple[str, ...]
    extra_index: str = ""
    #: Packages the lock leaves out (``--no-emit-package``).
    no_emit: tuple[str, ...] = ()
    #: Requirements that replace whatever the roots' own metadata asks for (``uv pip compile
    #: --override``): vllm-metal names a git commit of mlx-lm, which no hash can pin.
    overrides: tuple[str, ...] = ()
    #: The oldest macOS the lock's wheels may need (``MACOSX_DEPLOYMENT_TARGET``, ``"15.0"``);
    #: "" leaves uv's own floor. Only for a ``macos-*`` target.
    macos_target: str = ""
    #: ``uv pip compile --exclude-newer``: what makes a regeneration reproduce the file.
    exclude_newer: str = ""
    #: The lock file's own sha256, for the offline check.
    lock_sha256: str = ""
    #: False: a hand-written lock, checked by its sha256 only.
    generated: bool = True
    used_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        split_platform(self.target)
        _require_references(self.used_by)
        if not self.roots:
            raise ManifestError("roots is empty")
        _require_sha256(self.lock_sha256, "lock_sha256")
        if self.macos_target and not self.target.startswith("macos-"):
            raise ManifestError(f"macos_target is for a macos-* target, not {self.target!r}")
        if self.generated and not self.exclude_newer:
            raise ManifestError("a generated lock needs exclude_newer (it is what makes the "
                                "regeneration reproducible)")

    @property
    def id(self) -> str:
        return f"{self.engine}/{self.target}"

    @staticmethod
    def digest(data: bytes) -> str:
        """A lock's sha256, over its bytes with LF line ends: a checkout that writes CRLF (git
        on Windows) hashes the same."""
        return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()

    @property
    def lock_path(self) -> str:
        """Where the lock sits inside the package: ``engines/<kind>/backends/<engine>/locks/
        <os>-<arch>-<accelerator>.txt``. An engine's folder comes before its first lock."""
        os_name, arch, accelerator = split_platform(self.target)
        return f"{engine_folder(self.engine)}/locks/{os_name}-{arch}-{accelerator}.txt"


@dataclasses.dataclass(frozen=True)
class PinnedFile(Entry):
    """A file fetched from a URL, pinned by its exact size and sha256 (§6.7)."""

    id: str
    size: int
    sha256: str
    #: Where it is fetched from; empty only for a file that ships in a bundle (``Bundled``).
    url: str = ""
    platforms: tuple[str, ...] = ()
    used_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_size(self.size, "size")
        _require_sha256(self.sha256, "sha256")
        _require_references(self.used_by)
        for platform in self.platforms:
            split_platform(platform)
        if not self.url and not getattr(self, "bundle", ""):
            raise ManifestError("url is missing")


@dataclasses.dataclass(frozen=True)
class Bundled(PinnedFile):
    """A file of ours that ships inside a platform's release kit (``[[bundle]]``) rather than
    as a release asset of its own: ``bundle`` names the kit, ``path`` where it sits inside.
    Built here (``source``), or taken from its ``url`` when it is published elsewhere."""

    #: The ``[[bundle]]`` row it ships in (empty: it does not).
    bundle: str = ""
    #: Its path inside the bundle (``bin/gateway-worker-1.1.0-darwin-arm64``).
    path: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if bool(self.bundle) != bool(self.path):
            raise ManifestError("bundle and path come together")
        if self.path:
            _require_member_path(self.path)

    @property
    def filename(self) -> str:
        """Its file name: the last part of its bundle path, else of its URL."""
        return PurePosixPath(self.path).name if self.path else self.url.rsplit("/", 1)[-1]


@dataclasses.dataclass(frozen=True)
class PythonBuild(PinnedFile):
    kind: ClassVar[str] = "python"
    #: The python-build-standalone release (``"20261201"``).
    release: str = ""
    #: The full version (``"3.13.18"``).
    version: str = ""
    #: The target triple (``"aarch64-apple-darwin"``).
    target: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (self.release and self.target and re.fullmatch(r"\d+\.\d+\.\d+", self.version)):
            raise ManifestError("a python build needs release, target and a x.y.z version")

    @property
    def minor(self) -> tuple[int, int]:
        major, minor, _patch = self.version.split(".")
        return int(major), int(minor)


@dataclasses.dataclass(frozen=True)
class BinaryArchive(PinnedFile):
    kind: ClassVar[str] = "binary"
    #: Where the runnable binary sits inside the archive.
    member: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.member:
            raise ManifestError("a binary needs member (the binary's path in the archive)")


@dataclasses.dataclass(frozen=True)
class WheelFile(Bundled):
    kind: ClassVar[str] = "wheel"
    #: ``upstream`` (a published wheel, used as an archive) or ``ours`` (built from ``source``).
    origin: str = "upstream"
    #: An upstream library set's folder name (cuBLAS ``"12.8"``), or our wheel's version.
    version: str = ""
    #: Ours only: the folder the wheel is built from (``kernels/``).
    source: str = ""
    #: Ours only: where it is installed: an engine's venv (``engine:mlx``), or the gateway's
    #: own environment through one of omnia-infer's extras (``extra:kv``: a compiled wheel
    #: published to PyPI on its own tag, at its ``url``).
    install_into: tuple[str, ...] = ()
    #: Ours only: False keeps it out of every install plan (pinned and built, never
    #: installed: the vLLM extension's skeleton).
    enabled: bool = True
    #: Ours only: ``<package>==<version>`` the wheel is tested with, each pinned by every lock
    #: of the engines it is installed into; rendered into ``<source>/src/<import package>/
    #: patch/tested.py``, which its version guard reads.
    tested_with: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.origin not in ("upstream", "ours"):
            raise ManifestError(f"origin is 'upstream' or 'ours', not {self.origin!r}")
        if (self.origin == "ours") != bool(self.source and self.install_into):
            raise ManifestError("source and install_into are set for our own wheels, and "
                                "only for them")
        if any(not ref.startswith(("engine:", "extra:")) for ref in self.install_into):
            raise ManifestError("install_into names engines (engine:<name>) or extras "
                                "(extra:<name>)")
        if self.extras and not self.url:
            raise ManifestError("a wheel installed through an extra is published: it needs "
                                "its url")
        if self.origin == "upstream" and (self.tested_with or not self.enabled):
            raise ManifestError("tested_with and enabled are for our own wheels")
        for pin in self.tested_with:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*==[0-9][0-9A-Za-z.+!-]*", pin):
                raise ManifestError(f"tested_with: {pin!r} is not <package>==<version>")
        if self.bundle and self.origin != "ours":
            raise ManifestError("only our own wheels ship in a bundle")

    @property
    def engines(self) -> tuple[str, ...]:
        """Ours: the engines whose venv it is installed into (``install_into``'s
        ``engine:`` names)."""
        return tuple(ref[len("engine:"):] for ref in self.install_into
                     if ref.startswith("engine:"))

    @property
    def extras(self) -> tuple[str, ...]:
        """Ours: the omnia-infer extras that install it (``install_into``'s ``extra:``
        names)."""
        return tuple(ref[len("extra:"):] for ref in self.install_into
                     if ref.startswith("extra:"))

    @property
    def distribution(self) -> str:
        """The distribution its file name carries (``omnia_infer_kv-0.1.0-...whl`` ->
        ``omnia-infer-kv``)."""
        return package_name(self.filename.split("-", 1)[0])

    @property
    def package(self) -> str:
        """Ours: the import package (the distribution's name, ``-`` as ``_``)."""
        return self.id.replace("-", "_")


@dataclasses.dataclass(frozen=True)
class ArtifactFile(Bundled):
    kind: ClassVar[str] = "artifact"
    #: The folder it is built from.
    source: str = ""
    #: The omnia-infer release it is built for and published at (the native gateway worker's
    #: must equal its supervisor's).
    version: str = ""


@dataclasses.dataclass(frozen=True)
class SourceTarball(PinnedFile):
    kind: ClassVar[str] = "source"


@dataclasses.dataclass(frozen=True)
class BundleRow(Entry):
    """One platform's release kit, ``omnia-infer-<version>-<os>-<arch>.zip``: omnia-infer's own
    wheel, every ``Bundled`` row that names it, and a ``bundle.json`` of their sha256s. It
    carries no sha256 of its own: it holds the wheel these pins are generated into, so its
    bytes cannot be known here; the runtime verifies each member it takes (D39)."""

    kind: ClassVar[str] = "bundle"
    id: str
    url: str
    #: The omnia-infer release it is published at.
    version: str
    #: The one ``<os>-<arch>`` it is for.
    platform: str
    used_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_references(self.used_by)
        if split_platform(self.platform)[2] != "cpu" or self.platform.count("-") != 1:
            raise ManifestError(f"platform {self.platform!r} is one <os>-<arch>, no accelerator")
        if not self.version:
            raise ManifestError("version is missing")


@dataclasses.dataclass(frozen=True)
class WeightsFile:
    """One file of a weights row: a path in its repo (or a URL of its own) and its pin."""

    path: str
    size: int
    sha256: str
    #: A file not on Hugging Face's ``resolve`` scheme carries its own URL; ``path`` is then
    #: where it goes inside the model's folder.
    url: str = ""

    def __post_init__(self) -> None:
        if not self.path:
            raise ManifestError("a weights file needs a path")
        _require_size(self.size, f"{self.path}: size")
        _require_sha256(self.sha256, f"{self.path}: sha256")


@dataclasses.dataclass(frozen=True)
class WeightsRow(Entry):
    """One model variant's files: on Hugging Face (``repo`` at ``revision``, each written to
    ``<folder>/<path>``), or each at a URL of its own."""

    kind: ClassVar[str] = "weights"
    id: str
    files: tuple[WeightsFile, ...]
    repo: str = ""
    revision: str = ""
    folder: str = ""
    used_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_references(self.used_by)
        if not self.files:
            raise ManifestError("files is empty")
        own_urls = {bool(file.url) for file in self.files}
        if own_urls == {False} and not (self.repo and self.revision):
            raise ManifestError("files without a url need the row's repo and revision")
        if True in own_urls and (len(own_urls) > 1 or self.repo or self.revision or self.folder):
            raise ManifestError("files with a url of their own take no repo, revision or "
                                "folder, and every file then has one")

    def url_of(self, file: WeightsFile) -> str:
        return file.url or f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{file.path}"


#: Every table, in the order rows of different kinds are listed.
KINDS: tuple[type[Entry], ...] = (ToolRow, PythonBuild, LockRow, BinaryArchive, WheelFile,
                                  ArtifactFile, BundleRow, SourceTarball, WeightsRow)


class _Rows:
    """A TOML table's rows, typed by their dataclass's own fields: an unknown key, a missing
    one, or a value of the wrong type is an error naming the row."""

    _SCALARS: ClassVar[dict[str, type]] = {"str": str, "int": int, "bool": bool}

    @classmethod
    def build(cls, row_type: type, table: object, where: str):
        if not isinstance(table, dict):
            raise ManifestError(f"{where}: a row is a table, not {table!r}")
        fields = {f.name: f for f in dataclasses.fields(row_type) if f.init}
        unknown = sorted(set(table) - set(fields))
        if unknown:
            raise ManifestError(f"{where}: unknown key(s) {', '.join(unknown)}")
        values = {}
        for name, field in fields.items():
            if name in table:
                values[name] = cls._value(str(field.type), table[name], f"{where}.{name}")
            elif (field.default is dataclasses.MISSING
                  and field.default_factory is dataclasses.MISSING):
                raise ManifestError(f"{where}: {name} is missing")
        try:
            return row_type(**values)
        except ManifestError as exc:
            raise ManifestError(f"{where}: {exc}") from None

    @classmethod
    def _value(cls, annotation: str, value: object, where: str):
        if annotation == "tuple[WeightsFile, ...]":
            if not isinstance(value, list):
                raise ManifestError(f"{where}: a list of tables, not {value!r}")
            return tuple(cls.build(WeightsFile, item, f"{where}[{index}]")
                         for index, item in enumerate(value))
        if annotation == "tuple[str, ...]":
            if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise ManifestError(f"{where}: a list of strings, not {value!r}")
            return tuple(value)
        expected = cls._SCALARS[annotation]
        # bool is an int to Python, never to the manifest.
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            raise ManifestError(f"{where}: expected {annotation}, not {value!r}")
        return value


class Manifest:
    """Every pin, read from one TOML file: by kind, by reference and by name.

    ``deps`` is a repository tool: the installed package never reads this file, only the
    modules generated from it.
    """

    DEFAULT_PATH: ClassVar[str] = "deploy/deps/manifest.toml"
    SCHEMA: ClassVar[int] = 1

    def __init__(self, entries: tuple[Entry, ...]) -> None:
        seen: dict[str, Entry] = {}
        for entry in entries:
            if entry.id in seen:
                raise ManifestError(f"{entry.ref}: the id {entry.id!r} is used twice")
            seen[entry.id] = entry
        self._entries = entries
        self._check_bundles()

    def _check_bundles(self) -> None:
        """Each bundled file names a ``[[bundle]]`` row of its platform, at its own path."""
        bundles = {row.id: row for row in self.of_kind(BundleRow)}
        paths: set[tuple[str, str]] = set()
        for entry in self._entries:
            if not isinstance(entry, Bundled) or not entry.bundle:
                continue
            bundle = bundles.get(entry.bundle)
            if bundle is None:
                raise ManifestError(f"{entry.ref}: bundle {entry.bundle!r} names no [[bundle]]")
            if not entry.platforms or any(
                    "-".join(split_platform(platform)[:2]) != bundle.platform
                    for platform in entry.platforms):
                raise ManifestError(f"{entry.ref}: its platforms are not its bundle's "
                                    f"{bundle.platform}")
            if isinstance(entry, ArtifactFile) and entry.version not in ("", bundle.version):
                raise ManifestError(f"{entry.ref}: version {entry.version} is not its bundle's "
                                    f"{bundle.version}")
            if (bundle.id, entry.path) in paths:
                raise ManifestError(f"{entry.ref}: a second file at {entry.path} in {bundle.id}")
            paths.add((bundle.id, entry.path))

    def members(self, bundle: str) -> tuple[Bundled, ...]:
        """The files that ship in the ``[[bundle]]`` row ``bundle``, by path."""
        return tuple(sorted((entry for entry in self._entries
                             if isinstance(entry, Bundled) and entry.bundle == bundle),
                            key=lambda entry: entry.path))

    @classmethod
    def read(cls, path: Path) -> Manifest:
        """Raises:
        ManifestError: the file is missing, does not parse, or breaks the schema."""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ManifestError(f"cannot read the manifest {path}: {exc}") from None
        return cls.parse(text, str(path))

    @classmethod
    def parse(cls, text: str, where: str = "manifest") -> Manifest:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ManifestError(f"{where}: {exc}") from None
        if data.get("schema") != cls.SCHEMA:
            raise ManifestError(f"{where}: schema = {cls.SCHEMA} is required")
        tables = {row_type.kind: row_type for row_type in KINDS}
        unknown = sorted(set(data) - set(tables) - {"schema"})
        if unknown:
            raise ManifestError(f"{where}: unknown table(s) {', '.join(unknown)}")
        entries = []
        for kind, row_type in tables.items():
            rows = data.get(kind, [])
            if not isinstance(rows, list):
                raise ManifestError(f"{where}: {kind} is an array of tables ([[{kind}]])")
            entries.extend(_Rows.build(row_type, row, f"{where}: [[{kind}]] #{index + 1}")
                           for index, row in enumerate(rows))
        return cls(tuple(entries))

    def entries(self) -> tuple[Entry, ...]:
        return self._entries

    def of_kind(self, row_type: type) -> tuple:
        """Every row of ``row_type`` (exactly: a subclass is another table)."""
        return tuple(entry for entry in self._entries if type(entry) is row_type)

    def locks(self, engine: str = "") -> tuple[LockRow, ...]:
        """Every ``[[lock]]`` row, or ``engine``'s only."""
        return tuple(row for row in self.of_kind(LockRow) if not engine or row.engine == engine)

    def entry(self, ref: str) -> Entry:
        """The entry whose ``ref`` (``kind:id``) or id is ``ref``.

        Raises:
            KeyError: no entry has it.
        """
        for entry in self._entries:
            if ref in (entry.ref, entry.id):
                return entry
        raise KeyError(f"no manifest entry {ref!r}")

    def find(self, name: str) -> tuple[Entry, ...]:
        """The entries ``name`` stands for: a ref or an id, an id's leading part
        (``llamacpp`` for ``llamacpp-macos-arm64``), an engine's locks, or the locks that
        name a package among their roots (``mlx-lm``)."""
        package = package_name(name)
        found = []
        for entry in self._entries:
            if (name in (entry.ref, entry.id) or entry.id.startswith((f"{name}-", f"{name}/"))
                    or (isinstance(entry, LockRow)
                        and (entry.engine == name
                             or package in {package_name(root) for root in entry.roots}))):
                found.append(entry)
        return tuple(found)


def package_name(requirement: str) -> str:
    """A requirement's distribution name, normalised (PEP 503): ``misaki[en]`` -> ``misaki``."""
    name = re.split(r"[\[<>=!~;\s]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_sha256_updated(text: str, updates: dict[str, str]) -> str:
    """``text`` (a manifest) with each ``[[lock]]`` row's ``lock_sha256`` set from ``updates``
    (``{row id: sha256}``), every other byte kept: rows keep one key per line, as written."""
    out = []
    engine: Optional[str] = None
    target: Optional[str] = None
    in_lock = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            in_lock, engine, target = stripped == "[[lock]]", None, None
        elif in_lock:
            match = re.match(r'(engine|target)\s*=\s*"([^"]*)"', stripped)
            if match:
                engine, target = ((match.group(2), target) if match.group(1) == "engine"
                                  else (engine, match.group(2)))
            elif stripped.startswith("lock_sha256") and f"{engine}/{target}" in updates:
                indent = line[:len(line) - len(line.lstrip())]
                line = f'{indent}lock_sha256 = "{updates[f"{engine}/{target}"]}"\n'
        out.append(line)
    return "".join(out)
