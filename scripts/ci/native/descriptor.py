"""``Descriptor``: one native module's ``ci.toml``, read strictly.

    Command     one shell command of a stage, and the OSes it runs on
    Descriptor  a module: its folder, toolchain, OSes, the paths a change to which affects it,
                its environment and its commands by stage

A ``ci.toml`` sits in the module's folder::

    toolchain = "rust"                         # rust | go | python
    os = ["ubuntu", "macos", "windows"]
    paths = ["src/omnia_infer/core/kv_keys/**"]  # besides the module's own folder
    isolated = false                           # true: a venv of its own (python only)

    [env]
    KV_TESTS = "tests/core/kv_keys"

    [commands]                                 # stages run in this order, each optional
    setup = ["..."]
    format = ["cargo fmt --check"]
    lint = ["..."]
    test = ["cargo test"]
    build = ["..."]
    check = [{ run = "...", os = ["ubuntu"] }]  # a string, or a table naming its OSes

    [release]                                  # optional: what release.yml builds (spec.py)

Each command is a bash script run in the module's folder; ``$REPO`` is the repository root,
``$MODULE`` the module's folder, ``$OMNIA_CI_OUT`` a scratch folder of its own and ``$EXE``
``.exe`` on Windows (empty elsewhere).
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, ClassVar, Iterable, Mapping, Optional

from scripts.ci.native.release.spec import ReleaseSpec, ReleaseSpecError

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

OSES = ("ubuntu", "macos", "windows")
TOOLCHAINS = ("python", "rust", "go")
STAGES = ("setup", "format", "lint", "test", "build", "check")


class DescriptorError(ValueError):
    """A ``ci.toml`` that does not follow the schema above."""


@dataclasses.dataclass(frozen=True)
class Command:
    run: str
    oses: tuple[str, ...] = OSES

    def applies_to(self, os_name: str) -> bool:
        return os_name in self.oses


@dataclasses.dataclass(frozen=True)
class Descriptor:
    #: The module's folder, relative to the repository (``native/rust/kv-keys``).
    name: str
    folder: Path
    toolchain: str
    oses: tuple[str, ...]
    #: Globs (``**`` any depth, ``*`` within one folder), relative to the repository.
    paths: tuple[str, ...]
    isolated: bool = False
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    commands: Mapping[str, tuple[Command, ...]] = dataclasses.field(default_factory=dict)
    #: What ``release.yml`` builds of it (None: nothing).
    release: Optional[ReleaseSpec] = None

    FILENAME: ClassVar[str] = "ci.toml"
    KEYS: ClassVar[frozenset[str]] = frozenset(
        {"toolchain", "os", "paths", "isolated", "env", "commands", "release"})

    @classmethod
    def read(cls, path: Path, root: Path) -> Descriptor:
        """The descriptor at ``path`` (a ``ci.toml`` under ``root``).

        Raises:
            DescriptorError: the file is not valid TOML or breaks the schema.
        """
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            where = path.resolve().relative_to(root.resolve()).as_posix()
            raise DescriptorError(f"{where}: {error}") from error
        return cls.parse(data, path.parent, root)

    @classmethod
    def parse(cls, data: Mapping[str, Any], folder: Path, root: Path) -> Descriptor:
        name = folder.resolve().relative_to(root.resolve()).as_posix()
        where = f"{name}/{cls.FILENAME}"
        unknown = sorted(set(data) - cls.KEYS)
        if unknown:
            raise DescriptorError(f"{where}: unknown keys {unknown}")
        toolchain = data.get("toolchain")
        if toolchain not in TOOLCHAINS:
            raise DescriptorError(f"{where}: toolchain must be one of {list(TOOLCHAINS)}")
        oses = cls._oses(data.get("os"), where)
        paths = cls._strings(data.get("paths", []), f"{where}: paths")
        isolated = data.get("isolated", False)
        if not isinstance(isolated, bool) or (isolated and toolchain != "python"):
            raise DescriptorError(f"{where}: isolated is a bool, and only for python modules")
        env = data.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
            raise DescriptorError(f"{where}: env is a table of strings")
        commands = data.get("commands", {})
        if not isinstance(commands, dict) or set(commands) - set(STAGES):
            raise DescriptorError(f"{where}: commands is a table of the stages {list(STAGES)}")
        try:
            release = ReleaseSpec.parse(data["release"], OSES) if "release" in data else None
        except ReleaseSpecError as error:
            raise DescriptorError(f"{where}: {error}") from error
        return cls(name=name, folder=folder, toolchain=toolchain, oses=oses, paths=paths,
                   isolated=isolated, env=dict(env), release=release,
                   commands={stage: cls._commands(commands[stage], f"{where}: {stage}")
                             for stage in STAGES if stage in commands})

    def applies_to(self, os_name: str) -> bool:
        return os_name in self.oses

    def touched_by(self, changed: Iterable[str]) -> bool:
        """Whether a change to any of ``changed`` (repository paths) affects this module: one
        under its own folder, or one its ``paths`` match."""
        patterns = [self.glob(pattern) for pattern in (f"{self.name}/**", *self.paths)]
        return any(pattern.fullmatch(path) for path in changed for pattern in patterns)

    def stages(self, os_name: str) -> list[tuple[str, tuple[Command, ...]]]:
        """The stages with a command for ``os_name``, in order, each with those commands."""
        found = []
        for stage, commands in self.commands.items():
            mine = tuple(command for command in commands if command.applies_to(os_name))
            if mine:
                found.append((stage, mine))
        return found

    @staticmethod
    def glob(pattern: str) -> re.Pattern[str]:
        """``pattern`` as a regex: ``**`` any depth (``a/**`` matches ``a/b/c``), ``*`` and ``?``
        within one folder."""
        parts = re.split(r"(\*\*/?|\*|\?)", pattern)
        table = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
        return re.compile("".join(table.get(part, re.escape(part)) for part in parts))

    @staticmethod
    def _oses(value: Any, where: str) -> tuple[str, ...]:
        oses = Descriptor._strings(value, f"{where}: os")
        if not oses or set(oses) - set(OSES):
            raise DescriptorError(f"{where}: os is a non-empty list of {list(OSES)}")
        return oses

    @staticmethod
    def _strings(value: Any, where: str) -> tuple[str, ...]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise DescriptorError(f"{where} must be a list of strings")
        return tuple(value)

    @staticmethod
    def _commands(value: Any, where: str) -> tuple[Command, ...]:
        if not isinstance(value, list):
            raise DescriptorError(f"{where} must be a list of commands")
        commands = []
        for item in value:
            if isinstance(item, str):
                commands.append(Command(item))
            elif isinstance(item, dict) and set(item) <= {"run", "os"} and isinstance(
                    item.get("run"), str):
                oses = Descriptor._oses(item["os"], where) if "os" in item else OSES
                commands.append(Command(item["run"], oses))
            else:
                raise DescriptorError(f"{where}: a command is a string or {{ run, os }}")
        return tuple(commands)
