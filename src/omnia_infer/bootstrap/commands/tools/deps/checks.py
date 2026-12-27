"""``DepsCheck``: the manifest, its locks and its generated modules kept in step, offline (D39).

    Finding        one broken rule: the entry (or file) and what is wrong, with the fix
    VersionSpec    a requirement's version clauses (``>=1.1,<2``, ``==4.57.*``), enough of
                   PEP 440 to check a pin against its root
    DepsCheck      ``run(manifest, codebase)``: every rule's findings

The rules: each generated module equals its render; each lock's sha256 equals its row's, its
roots are pinned inside their specs and its ``no_emit`` packages are left out; every lock file
has a row; every ``used_by`` reference resolves; every URL is ``https://`` (never a machine
path) and names no branch, whose files are replaced one day; each of our wheels' ``source`` folder
exists and each extra that installs it admits its version; each extension
(``extensions/omnia_ext/<name>/extension.toml``) was tested with what its engine's locks pin. Sizes
and sha256 shapes are the manifest's own schema (``ManifestError``).
"""

from __future__ import annotations

import dataclasses
import re
import sys
from typing import Callable, ClassVar, Iterator, Optional

from omnia_infer.bootstrap.commands.tools.deps.impact import Codebase
from omnia_infer.bootstrap.commands.tools.deps.manifest import (
    BundleRow,
    LockRow,
    Manifest,
    ManifestError,
    PinnedFile,
    WeightsRow,
    WheelFile,
    package_name,
)
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]


@dataclasses.dataclass(frozen=True)
class Finding:
    entry: str
    message: str


class VersionSpec:
    """A requirement's version clauses, each ``<op><version>``; a version satisfies the spec
    when it satisfies every clause (a local version, ``+cu126``, is compared without it)."""

    _CLAUSE = re.compile(r"(~=|==|!=|<=|>=|<|>)\s*([0-9][0-9A-Za-z.*+!-]*)$")

    def __init__(self, text: str) -> None:
        self.clauses = []
        for clause in filter(None, (part.strip() for part in text.split(","))):
            match = self._CLAUSE.match(clause)
            if match is None:
                raise ManifestError(f"{clause!r} is not a version clause")
            self.clauses.append((match.group(1), match.group(2)))

    @classmethod
    def of_requirement(cls, requirement: str) -> VersionSpec:
        """The spec after a requirement's name and extras (``misaki[en]`` has none)."""
        return cls(re.sub(r"^\s*[A-Za-z0-9_.\-]+(\[[^\]]*\])?", "", requirement, count=1))

    def admits(self, version: str) -> bool:
        have = self._release(version)
        return all(self._holds(op, have, want) for op, want in self.clauses)

    @staticmethod
    def _release(version: str) -> tuple[int, ...]:
        match = re.match(r"\d+(\.\d+)*", version.split("+", 1)[0])
        return tuple(int(part) for part in match.group(0).split(".")) if match else ()

    @classmethod
    def _holds(cls, op: str, have: tuple[int, ...], want_text: str) -> bool:
        if want_text.endswith(".*"):
            prefix = cls._release(want_text[:-2])
            hit = have[:len(prefix)] == prefix
            return hit if op == "==" else not hit
        want = cls._release(want_text)
        width = max(len(have), len(want))
        a, b = have + (0,) * (width - len(have)), want + (0,) * (width - len(want))
        if op == "~=":
            return a >= b and have[:len(want) - 1] == want[:len(want) - 1]
        return {"==": a == b, "!=": a != b, "<=": a <= b, ">=": a >= b, "<": a < b,
                ">": a > b}[op]


class DepsCheck:
    """Every rule, over one manifest and the repository it describes."""

    _PIN: ClassVar[re.Pattern] = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)==([^\s\\;]+)",
                                            re.M)
    #: A direct-URL pin, ``name @ https://...whl`` (vllm-metal's wheels: no index has them).
    _URL_PIN: ClassVar[re.Pattern] = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*) @ (\S+)", re.M)
    _BRANCH: ClassVar[re.Pattern] = re.compile(r"/(main|master|HEAD)/")

    def __init__(self, renderer: Optional[PinsRenderer] = None) -> None:
        self._renderer = renderer or PinsRenderer()

    def run(self, manifest: Manifest, codebase: Codebase) -> tuple[Finding, ...]:
        rules: tuple[Callable[[Manifest, Codebase], Iterator[Finding]], ...] = (
            self._generated, self._locks, self._orphan_locks, self._references, self._urls,
            self._ours, self._extensions)
        return tuple(finding for rule in rules for finding in rule(manifest, codebase))

    def _generated(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        try:
            rendered = self._renderer.render(manifest)
        except (ManifestError, KeyError) as exc:
            yield Finding("manifest", f"cannot render the pins modules: {exc}")
            return
        for path, text in rendered.items():
            try:
                current = (codebase.root / path).read_text(encoding="utf-8")
            except OSError:
                current = None
            if current != text:
                yield Finding(path, "differs from the manifest: run `omnia-infer deps "
                                    "generate` (never edit a generated file by hand)")

    def _locks(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        for row in manifest.locks():
            try:
                data = codebase.lock_file(row).read_bytes()
            except OSError:
                yield Finding(row.ref, f"its lock {row.lock_path} is missing: run `python "
                                       f"scripts/deps/lock_engines.py {row.engine}`")
                continue
            if LockRow.digest(data) != row.lock_sha256:
                yield Finding(row.ref, "lock_sha256 is not the lock file's: run `omnia-infer "
                                       "deps generate` after regenerating the lock")
            if row.generated:
                yield from self._pins(row, data.decode("utf-8"))

    def _pins(self, row: LockRow, text: str) -> Iterator[Finding]:
        pins = {package_name(name): version for name, version in self._PIN.findall(text)}
        urls = {package_name(name): url for name, url in self._URL_PIN.findall(text)}
        for root in row.roots:
            name = package_name(root)
            _, at, url = root.partition(" @ ")
            if at:
                if urls.get(name) != url.strip():
                    yield Finding(row.ref, f"the root {root!r} is not pinned in its lock")
                continue
            version = pins.get(name)
            if version is None:
                yield Finding(row.ref, f"the root {root!r} is not pinned in its lock")
            elif not VersionSpec.of_requirement(root).admits(version):
                yield Finding(row.ref, f"the lock pins {name}=={version}, outside {root!r}")
        for package in row.no_emit:
            if package_name(package) in pins:
                yield Finding(row.ref, f"no_emit names {package!r}, yet the lock pins it")
        if row.extra_index and f"--extra-index-url {row.extra_index}" not in text:
            yield Finding(row.ref, f"the lock does not record its index {row.extra_index}")

    def _orphan_locks(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        rows = {row.lock_path for row in manifest.locks()}
        engines = codebase.root / Codebase.PACKAGE / "engines"
        for path in sorted(engines.glob("*/backends/*/locks/*.txt")):
            rel = path.relative_to(codebase.root / Codebase.PACKAGE).as_posix()
            if rel not in rows:
                yield Finding(rel, "a lock file no [[lock]] row describes")

    def _references(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        jobs = codebase.ci_jobs()
        for entry in manifest.entries():
            for ref in (*entry.used_by, *getattr(entry, "install_into", ())):
                kind, _, target = ref.partition(":")
                if not self._resolves(kind, target, codebase, jobs):
                    yield Finding(entry.ref, f"used_by {ref!r} names no such {kind}")

    @staticmethod
    def _resolves(kind: str, target: str, codebase: Codebase, jobs: frozenset[str]) -> bool:
        if kind == "engine":
            return target in codebase.engines
        if kind == "extra":
            return target in codebase.extras()
        if kind == "model":
            return target in codebase.models
        if kind == "module":
            return codebase.module_file(target) is not None
        if kind == "test":
            return (codebase.root / target).exists()
        return target in jobs

    def _urls(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        for entry in manifest.entries():
            urls: tuple[str, ...] = ()
            if isinstance(entry, PinnedFile):
                urls = (entry.url,) if entry.url else ()
            elif isinstance(entry, BundleRow):
                urls = (entry.url,)
            elif isinstance(entry, WeightsRow):
                urls = tuple(entry.url_of(file) for file in entry.files)
            elif isinstance(entry, LockRow) and entry.extra_index:
                urls = (entry.extra_index,)
            for url in urls:
                if not url.startswith("https://"):
                    yield Finding(entry.ref, f"{url!r} is not an https:// URL (a machine path "
                                             "or a plain-HTTP fetch never ships)")
                if self._BRANCH.search(url):
                    yield Finding(entry.ref, f"{url!r} names a branch, and what lies there "
                                             "changes: name a tag or a commit")

    def _ours(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        for row in manifest.of_kind(WheelFile):
            if row.origin != "ours":
                continue
            if not (codebase.root / row.source / "pyproject.toml").is_file():
                yield Finding(row.ref, f"its source {row.source!r} has no pyproject.toml")
            yield from self._extra_pins(codebase, row)

    @staticmethod
    def _extra_pins(codebase: Codebase, row: WheelFile) -> Iterator[Finding]:
        """Each extra that installs ``row`` names its distribution at a spec admitting the
        row's version (``omnia-infer-kv==0.1.*`` for 0.1.0)."""
        extras = codebase.extras()
        for extra in row.extras:
            requirements = [req for req in extras.get(extra, ())
                            if package_name(req) == row.distribution]
            if extra in extras and not requirements:
                yield Finding(row.ref, f"the [{extra}] extra does not name {row.distribution}")
            for requirement in requirements:
                if not VersionSpec.of_requirement(requirement).admits(row.version):
                    yield Finding(row.ref, f"the [{extra}] extra asks for {requirement!r}, "
                                           f"which leaves out {row.version}")

    def _extensions(self, manifest: Manifest, codebase: Codebase) -> Iterator[Finding]:
        """Each of our extensions was tested with the versions its engine's locks pin: a change made
        inside an engine is made on a tested version only, so a raised lock would switch it off."""
        for path in sorted(codebase.root.glob("extensions/omnia_ext/*/extension.toml")):
            listed = tomllib.loads(path.read_text(encoding="utf-8"))
            name = path.relative_to(codebase.root).as_posix()
            for lock in manifest.locks(listed["engine"]):
                if lock.target not in listed["platforms"]:
                    continue
                try:
                    text = codebase.lock_file(lock).read_text(encoding="utf-8")
                except OSError:
                    continue  # _locks says the lock is missing
                pins = {package_name(n): v for n, v in self._PIN.findall(text)}
                for package, tested in listed["tested_with"].items():
                    pinned = pins.get(package_name(package))
                    if pinned not in tested:
                        yield Finding(name, f"{lock.ref} pins {package}=={pinned}, which it was "
                                            "never tested with: run extensions/tests with that "
                                            "lock, then add the version to tested_with")
