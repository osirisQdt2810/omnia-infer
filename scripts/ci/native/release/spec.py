"""``ReleaseSpec``: a module's ``[release]`` table, what ``release.yml`` builds of it.

    WheelTarget  one wheel's build: the runner OS, and maturin's target and manylinux policy
    WheelSpec    the wheels a module publishes, and on which tag
    ReleaseSpec  a module's kit members (``bundle``) and its wheels, on PyPI (``pypi``) or on a
                 GitHub release of their own tag (``github``), each optional

::

    [release]
    # The files this module puts in the release kits (omnia-infer-<version>-<os>-<arch>.zip),
    # written into $OMNIA_CI_DIST by these commands on Linux at omnia-infer's v<version> tag;
    # each must be a manifest row whose `bundle` names a kit (matched by sha256).
    bundle = ['cd "$REPO" && python -m scripts.build.gateway_worker --out "$OMNIA_CI_DIST"']

    [release.pypi]
    builder = "maturin"         # one wheel per target (PyO3/maturin-action), and the sdist
    tag = "kv-keys"             # optional: its own version, released alone on kv-keys-v<v>;
                                # without it, on omnia-infer's v<version> tag
    sdist = true
    targets = [
        { os = "macos", target = "aarch64-apple-darwin" },
        { os = "ubuntu", target = "x86_64-unknown-linux-gnu", manylinux = "2_28" },
    ]

    [release.github]            # the same keys; ``tag`` is required: the release it attaches to
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Optional, Sequence


class ReleaseSpecError(ValueError):
    """A ``[release]`` table that does not follow the schema above (``Descriptor`` says which
    file)."""


@dataclasses.dataclass(frozen=True)
class WheelTarget:
    os: str
    #: maturin's ``--target``.
    target: str
    #: maturin's manylinux policy (empty: ``auto``).
    manylinux: str = ""

    KEYS: ClassVar[frozenset[str]] = frozenset({"os", "target", "manylinux"})


@dataclasses.dataclass(frozen=True)
class WheelSpec:
    builder: str
    targets: tuple[WheelTarget, ...]
    sdist: bool = False
    #: Its own tag prefix (``kv-keys``: released on ``kv-keys-v<version>``); empty: on
    #: omnia-infer's ``v<version>``.
    tag: str = ""

    BUILDERS: ClassVar[tuple[str, ...]] = ("maturin",)
    KEYS: ClassVar[frozenset[str]] = frozenset({"builder", "targets", "sdist", "tag"})


@dataclasses.dataclass(frozen=True)
class ReleaseSpec:
    #: Commands writing this module's kit members into ``$OMNIA_CI_DIST``.
    bundle: tuple[str, ...] = ()
    pypi: Optional[WheelSpec] = None
    github: Optional[WheelSpec] = None

    KEYS: ClassVar[frozenset[str]] = frozenset({"bundle", "pypi", "github"})

    @classmethod
    def parse(cls, data: Any, oses: Sequence[str]) -> ReleaseSpec:
        """Raises:
            ReleaseSpecError: ``data`` breaks the schema (a target's os must be in ``oses``).
        """
        if not isinstance(data, dict) or not data or set(data) - cls.KEYS:
            raise ReleaseSpecError(f"release is a table of {sorted(cls.KEYS)}")
        bundle = data.get("bundle", [])
        if not isinstance(bundle, list) or not all(isinstance(item, str) for item in bundle):
            raise ReleaseSpecError("release: bundle is a list of commands")
        wheels = {place: cls._wheels(f"release.{place}", data[place], oses)
                  for place in ("pypi", "github") if place in data}
        if "github" in wheels and not wheels["github"].tag:
            raise ReleaseSpecError("release.github: tag is required (omnia-infer's own release "
                                   "holds the kits only)")
        return cls(bundle=tuple(bundle), **wheels)

    @staticmethod
    def _wheels(where: str, data: Any, oses: Sequence[str]) -> WheelSpec:
        if not isinstance(data, dict) or set(data) - WheelSpec.KEYS:
            raise ReleaseSpecError(f"{where} is a table of {sorted(WheelSpec.KEYS)}")
        if data.get("builder") not in WheelSpec.BUILDERS:
            raise ReleaseSpecError(f"{where}: builder must be one of {list(WheelSpec.BUILDERS)}")
        tag = data.get("tag", "")
        if not isinstance(tag, str) or tag.startswith("v") or "/" in tag:
            raise ReleaseSpecError(f"{where}: tag is a prefix not starting with v (kv-keys)")
        sdist = data.get("sdist", False)
        targets = data.get("targets")
        if not isinstance(sdist, bool) or not isinstance(targets, list) or not targets:
            raise ReleaseSpecError(f"{where}: sdist is a bool, targets a non-empty list")
        parsed = []
        for item in targets:
            if (not isinstance(item, dict) or set(item) - WheelTarget.KEYS
                    or item.get("os") not in oses or not isinstance(item.get("target"), str)
                    or not isinstance(item.get("manylinux", ""), str)):
                raise ReleaseSpecError(f"{where}: a target is {{ os, target, manylinux }}, its "
                                       f"os one of {list(oses)}")
            parsed.append(WheelTarget(**item))
        return WheelSpec(builder=data["builder"], targets=tuple(parsed), sdist=sdist, tag=tag)
