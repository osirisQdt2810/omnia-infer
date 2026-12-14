"""``ModuleRunner``: one module's commands, stage by stage, inside one ``::group::<module>`` of the
job's log.

    Outcome       a module's result: passed, or the stage and command that failed
    ModuleRunner  runs a module; a failing command ends that module (later stages build on the
                  earlier ones), never the run: the caller goes on to the next module

Every command runs under bash (Git Bash on Windows, as a workflow's ``shell: bash`` does) with
``-eo pipefail``, in the module's folder, with the variables ``descriptor`` documents.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Tuple

from scripts.ci.native.descriptor import Command, Descriptor

#: ``(script, cwd, env) -> exit code``.
Executor = Callable[[str, Path, Mapping[str, str]], int]
#: A stage's name and its commands.
Stage = Tuple[str, Sequence[Command]]


@dataclasses.dataclass(frozen=True)
class Outcome:
    name: str
    passed: bool
    seconds: float
    #: The stage and the command that failed (None when it passed).
    failed_stage: Optional[str] = None
    failed_command: Optional[str] = None


class ModuleRunner:
    def __init__(self, root: Path, os_name: str, executor: Optional[Executor] = None,
                 scratch: Optional[Path] = None) -> None:
        self._root = root.resolve()
        self._os = os_name
        self._execute = executor or self._bash
        base = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
        self._scratch = scratch or Path(base) / "omnia-ci"

    def run(self, module: Descriptor, stages: Optional[Sequence[Stage]] = None,
            extra_env: Optional[Mapping[str, str]] = None) -> Outcome:
        """``module``'s commands for this OS (or ``stages``, the release's), in a log group;
        stops at its first failure."""
        started = time.monotonic()
        failed: Optional[tuple[str, str]] = None
        print(f"::group::{module.name}", flush=True)
        try:
            env = {**self.environment(module), **(extra_env or {})}
            for stage, commands in module.stages(self._os) if stages is None else stages:
                for command in commands:
                    print(f"[{module.name}] {stage}: {command.run.strip()}", flush=True)
                    code = self._execute(command.run, module.folder, env)
                    if code != 0:
                        failed = (stage, command.run.strip())
                        print(f"[{module.name}] {stage} failed (exit {code})", flush=True)
                        break
                if failed:
                    break
        except (OSError, subprocess.CalledProcessError) as error:
            failed = ("setup", f"preparing the module: {error}")
        finally:
            print("::endgroup::", flush=True)
        seconds = time.monotonic() - started
        if failed:
            first_line = failed[1].splitlines()[0]
            print(f"::error title={module.name}::{failed[0]} failed: {first_line}", flush=True)
            return Outcome(module.name, False, seconds, *failed)
        return Outcome(module.name, True, seconds)

    def environment(self, module: Descriptor) -> dict[str, str]:
        """The environment ``module``'s commands run in (an isolated module's venv made here)."""
        out = self._scratch / module.name.replace("/", "-")
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **module.env, "REPO": self._root.as_posix(),
               "MODULE": module.folder.resolve().as_posix(), "OMNIA_CI_OUT": out.as_posix(),
               "EXE": ".exe" if self._os == "windows" else ""}
        if module.isolated:
            venv = out / "venv"
            if not venv.exists():
                self._make_venv(venv)
            scripts = venv / ("Scripts" if os.name == "nt" else "bin")
            env.pop("PYTHONHOME", None)
            env["VIRTUAL_ENV"] = str(venv)
            env["PATH"] = os.pathsep.join([str(scripts), env.get("PATH", "")])
        return env

    @staticmethod
    def _make_venv(venv: Path) -> None:
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

    @classmethod
    def _bash(cls, script: str, cwd: Path, env: Mapping[str, str]) -> int:
        return subprocess.run([*cls.shell(), script], cwd=cwd, env=dict(env)).returncode

    @staticmethod
    def shell() -> Sequence[str]:
        """bash, as a workflow's ``shell: bash`` runs it; on Windows Git Bash's, not the WSL
        launcher an earlier PATH entry may name."""
        bash = shutil.which("bash") or "bash"
        if os.name == "nt":
            git_bash = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"), "Git", "bin",
                            "bash.exe")
            bash = str(git_bash) if git_bash.is_file() else bash
        return (bash, "--noprofile", "--norc", "-eo", "pipefail", "-c")
