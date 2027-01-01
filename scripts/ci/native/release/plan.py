"""``ReleasePlan``: what one tag releases, as ``release.yml``'s jobs read it.

    ReleaseError  a tag that releases nothing, or whose version is not the code's
    ReleaseTag    ``v<version>`` (omnia-infer's) or ``<module tag>-v<version>`` (one module's own)
    ReleasePlan   the wheels' build matrix of the modules the tag releases, where they go (PyPI,
                  or the tag's own GitHub release), and whether the tag builds the release kits
                  (omnia-infer's own tags only)

A module releases on omnia-infer's tag unless its ``[release.pypi]`` or ``[release.github]`` names a
``tag`` of its own
(``kv-keys``: its own version, on ``kv-keys-v<version>``); any module may, with no workflow
edit. The kits (one zip per platform) are built at omnia-infer's tags from every module's
``[release] bundle`` commands.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import ClassVar, Iterable, Optional

from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.descriptor import Descriptor


class ReleaseError(ValueError):
    """The tag cannot be released as it stands."""


@dataclasses.dataclass(frozen=True)
class ReleaseTag:
    #: The module tag prefix (``kv-keys``); empty for omnia-infer's own.
    prefix: str
    version: str

    _PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"(?:(?P<prefix>.+)-)?v(?P<version>\d.*)")

    @classmethod
    def parse(cls, tag: str) -> ReleaseTag:
        match = cls._PATTERN.fullmatch(tag)
        if match is None:
            raise ReleaseError(f"{tag!r} is neither v<version> nor <module tag>-v<version>")
        return cls(match.group("prefix") or "", match.group("version"))


class ReleasePlan:
    def __init__(self, catalog: ModuleCatalog, tag: ReleaseTag,
                 package_version: Optional[str] = None) -> None:
        """``package_version``: omnia-infer's own (``src/omnia_infer/__init__.py``), which an
        omnia-infer tag must equal.

        Raises:
            ReleaseError: the tag's version is not the package's, or it releases nothing.
        """
        self.tag = tag
        if not tag.prefix and package_version is not None and tag.version != package_version:
            raise ReleaseError(f"the tag is v{tag.version}, the package {package_version}")
        self.pypi = [module for module in catalog.modules() if module.release
                     and module.release.pypi and module.release.pypi.tag == tag.prefix]
        self.github = [module for module in catalog.modules() if module.release
                       and module.release.github and module.release.github.tag == tag.prefix]
        self.bundled = self.bundled_modules(catalog) if not tag.prefix else []
        if not self.pypi and not self.github and not self.bundled:
            raise ReleaseError(f"no module releases on a {tag.prefix or 'omnia-infer'} tag")

    @staticmethod
    def package_version(root: Path) -> str:
        """omnia-infer's ``__version__``, read without importing it."""
        text = (root / "src" / "omnia_infer" / "__init__.py").read_text(encoding="utf-8")
        match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, flags=re.M)
        if match is None:
            raise ReleaseError("src/omnia_infer/__init__.py has no __version__")
        return match.group(1)

    def matrix(self) -> list[dict[str, str]]:
        """One entry a wheel's build: the module, the runner, maturin's command and arguments."""
        entries = []
        wheels = [("pypi", module, module.release.pypi) for module in self.pypi]
        wheels += [("github", module, module.release.github) for module in self.github]
        for place, module, spec in wheels:
            builds = [(target.os, target.target, target.manylinux or "auto", "build",
                       "--release --out dist") for target in spec.targets]
            if spec.sdist:
                builds.append(("ubuntu", "", "auto", "sdist", "--out dist"))
            for os_name, target, manylinux, command, args in builds:
                label = target or command
                entries.append({"name": f"{module.name} ({label})", "module": module.name,
                                "os": os_name, "target": target, "manylinux": manylinux,
                                "command": command, "args": args,
                                "artifact": f"{place}-{module.name.replace('/', '-')}-{label}"})
        return entries

    def toolchains(self) -> frozenset[str]:
        """What the kits' builds need set up."""
        return ModuleCatalog.toolchains(self.bundled)

    def outputs(self) -> dict[str, str]:
        """``$GITHUB_OUTPUT``'s values for ``release.yml``."""
        flag = {True: "true", False: "false"}
        return {"version": self.tag.version, "matrix": json.dumps(self.matrix()),
                "pypi": flag[bool(self.pypi)], "github": flag[bool(self.github)],
                "bundles": flag[bool(self.bundled)],
                "go": flag["go" in self.toolchains()],
                "rust": flag["rust" in self.toolchains()]}

    def misnamed(self, files: Iterable[Path]) -> list[str]:
        """The files a module's own tag built that do not carry its version (a tag that is not
        the version the module's sources say)."""
        if not self.tag.prefix:
            return []
        version = self.tag.version.replace("-", "_")
        return [path.name for path in files
                if f"-{self.tag.version}" not in path.name and f"-{version}" not in path.name]

    @staticmethod
    def bundled_modules(catalog: ModuleCatalog) -> list[Descriptor]:
        """The modules with kit members (``[release] bundle``)."""
        return [module for module in catalog.modules() if module.release and module.release.bundle]
