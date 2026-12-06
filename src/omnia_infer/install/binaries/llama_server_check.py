"""The operator's own ``llama-server`` (``[devices] operator_binaries.llamacpp``): there,
executable, and built for which backend; and, once, as ``prepare`` sets it, whether its
``--version`` runs here. Moved unchanged from 0.5's ``managed/llama_server/
llama_server_check.py``, except its imports (``serving.process``, not ``engines.process``).
"""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from omnia_infer.devices.support import Reason
from omnia_infer.serving.process import FailureOutput, LibraryPath

#: The backend a server's ``--version`` names; HIP first, since a HIP build also says CUDA.
_SAID = (("rocm", re.compile(r"\bROCm\b|\bHIP\b")), ("cuda", re.compile(r"CUDA", re.I)),
         ("metal", re.compile(r"Metal", re.I)), ("vulkan", re.compile(r"Vulkan", re.I)))
#: A backend's library beside the server (a build that loads its backends at runtime).
_LIBRARIES = (("rocm", "ggml-hip"), ("cuda", "ggml-cuda"), ("metal", "ggml-metal"),
             ("vulkan", "ggml-vulkan"))
#: What a backend linked into the server leaves in its file.
_LINKED = (("rocm", b"hipGetDeviceCount"), ("cuda", b"ggml_cuda_init"),
          ("metal", b"ggml_metal_init"), ("vulkan", b"ggml_vulkan"))
_CHUNK = 8 * 1024 * 1024


class EngineUnusable(RuntimeError):
    """A llama-server that cannot run here: a stable ``reason_code`` (``glibc_too_old`` or
    ``engine_unusable``) and an English message saying why."""

    def __init__(self, message: str, reason_code: str = Reason.ENGINE_UNUSABLE) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def shown(path: Path) -> str:
    """``path`` as a message reaching token holders shows it: the user's home as ``~``."""
    return FailureOutput("").mask(str(path))


@dataclasses.dataclass(frozen=True)
class LocalLlamaServer:
    path: Path
    backend: str = ""
    version: str = ""


class LlamaServerCheck:
    """:meth:`inspect` looks at the file only; :meth:`verify` (for ``prepare``) also runs its
    ``--version``."""

    timeout_seconds = 30.0

    def __init__(self, run: Callable[..., Any] = subprocess.run) -> None:
        self._run = run
        self._backends: dict[tuple, str] = {}

    def inspect(self, binary: Path) -> LocalLlamaServer:
        """Raises :class:`EngineUnusable` when it is missing or not executable."""
        path = Path(binary).expanduser()
        if not path.is_file():
            raise EngineUnusable(f"{shown(path)} does not exist")
        if os.name != "nt" and not os.access(path, os.X_OK):
            raise EngineUnusable(f"{shown(path)} is not executable")
        stat = path.stat()
        key = (str(path.absolute()), stat.st_mtime_ns, stat.st_size)
        if key not in self._backends:
            self._backends[key] = self.backend_of(path)
        return LocalLlamaServer(path, self._backends[key])

    def verify(self, binary: Path, library_path: Sequence[Path] = ()) -> LocalLlamaServer:
        """Raises :class:`EngineUnusable` for missing, not executable, or a failed
        ``--version`` (the loader's own words; a too-old glibc/libstdc++ is ``glibc_too_old``)."""
        server = self.inspect(binary)
        env = LibraryPath.prepend(dict(os.environ), [str(p) for p in library_path])
        name = shown(server.path)
        try:
            done = self._run([str(server.path), "--version"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             timeout=self.timeout_seconds, check=False,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            raise EngineUnusable(f"{name} did not answer --version within "
                                 f"{self.timeout_seconds:.0f} s") from None
        except OSError as exc:
            raise EngineUnusable(f"{name} could not be run: {exc.strerror or exc}") from None
        text = (done.stdout or b"").decode("utf-8", errors="replace")
        if done.returncode != 0:
            output = FailureOutput(text)
            raise EngineUnusable(
                f"{name} --version exited with code {done.returncode}: "
                f"{output.summary() or 'it printed nothing'}",
                Reason.GLIBC_TOO_OLD if output.runtime_too_old else Reason.ENGINE_UNUSABLE)
        version = re.search(r"version:\s*(.+)", text)
        said = next((backend for backend, pattern in _SAID if pattern.search(text)), "")
        return dataclasses.replace(server, backend=said or server.backend,
                                   version=version.group(1).strip() if version else "")

    @staticmethod
    def backend_of(path: Path) -> str:
        real = path.resolve()
        try:
            beside = [p.name.lower() for p in real.parent.iterdir()]
        except OSError:
            beside = []
        for backend, library in _LIBRARIES:
            if any(library in name for name in beside):
                return backend
        return LlamaServerCheck._linked(real) or "cpu"

    @staticmethod
    def _linked(path: Path) -> str:
        seen: set[str] = set()
        tail = b""
        try:
            with open(path, "rb") as file:
                while chunk := file.read(_CHUNK):
                    window = tail + chunk
                    seen.update(name for name, marker in _LINKED if marker in window)
                    tail = window[-64:]
        except OSError:
            return ""
        return next((name for name, _ in _LINKED if name in seen), "")


#: The check every install/admin report shares, so a server's file is read once per change.
DEFAULT_CHECK = LlamaServerCheck()
