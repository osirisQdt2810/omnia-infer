"""Which ``llama-server`` runs a managed home's llama.cpp models, and whether it can run here.

For each backend it is one of two, never a fallback from one to the other:

1. the operator's own, set explicitly with ``init --llamacpp-binary PATH`` (``[managed]
   llamacpp_binary``): used as it is, and never replaced by a prebuilt build;
2. otherwise the pinned prebuilt build, unless this Linux's glibc or libstdc++ is older than it
   needs: the backend then has none (``glibc_too_old``), and nothing is downloaded.

Both are decided from cheap static checks, never by starting anything: the C/C++ runtime's
versions against the build's pinned requirement, and whether the operator's file is there and
executable. Only ``init --llamacpp-binary`` runs the operator's server (its ``--version``), once,
when the operator sets it, so a server that cannot start is refused with the loader's own words
before it is written into the config.

    LlamaServerCheck   the operator's server: there and executable, its backend; ``--version``
    LocalLlamaServer   what is known of it
    LlamaServers       the choice above, per backend
    LlamaServerChoice  that choice, or why there is none
"""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from omnia_infer.devices import Host, Reason, Support
from omnia_infer.engines.base import prepend_library_path
from omnia_infer.engines.diagnostics import FailureOutput
from omnia_infer.managed.pins import LlamaCppBuild, LlamaCppBuilds

#: The backend a server's ``--version`` names (a build that loads its backends at runtime says
#: which it loaded); HIP first, since a HIP build also says CUDA.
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
    """What is known of the operator's own llama-server."""

    path: Path
    #: ``cuda``, ``rocm``, ``metal``, ``vulkan`` or ``cpu``, as far as can be told.
    backend: str = ""
    #: What its ``--version`` said; "" until it was run (``init`` runs it).
    version: str = ""


class LlamaServerCheck:
    """The operator's llama-server: :meth:`inspect` looks at the file only, :meth:`verify` (for
    ``init``) also runs its ``--version``."""

    timeout_seconds = 30.0

    def __init__(self, run: Callable[..., Any] = subprocess.run) -> None:
        self._run = run
        #: (path, mtime, size) -> its backend, read once per file as it is now.
        self._backends: dict[tuple, str] = {}

    def inspect(self, binary: Path) -> LocalLlamaServer:
        """The file is there and executable, and the backend it was built for.

        Raises:
            EngineUnusable: it is missing, or not executable.
        """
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
        """:meth:`inspect`, then its ``--version``: whether the loader resolves its libraries.

        Raises:
            EngineUnusable: missing, not executable, or ``--version`` failed; the loader's own
                words are in the message (``version `GLIBC_2.38' not found``), and a too-old
                glibc or libstdc++ is ``glibc_too_old``.
        """
        server = self.inspect(binary)
        env = prepend_library_path(dict(os.environ), [str(p) for p in library_path])
        name = shown(server.path)
        try:
            done = self._run([str(server.path), "--version"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             timeout=self.timeout_seconds, check=False,
                             # A gateway started without a console (by Omnia) would flash one.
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
        """The backend a server was built for, from its file: the backend libraries beside it,
        or what a backend linked into it leaves there; ``cpu`` when there is neither."""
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
        """The first backend whose marker is in the file, read in chunks (a CUDA build linked
        statically is hundreds of MB)."""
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


#: The check every capability report shares, so a server's file is read once per change.
DEFAULT_CHECK = LlamaServerCheck()


@dataclasses.dataclass(frozen=True)
class LlamaServerChoice:
    """The llama-server for one backend, or why there is none (``refusal``)."""

    backend: str
    #: ``local`` (the operator's own), ``pinned``, or "" for none.
    source: str = ""
    build: Optional[LlamaCppBuild] = None
    local: Optional[LocalLlamaServer] = None
    #: The configured path, for an operator's server that is not usable.
    path: Optional[Path] = None
    refusal: Optional[Support] = None

    @property
    def usable(self) -> bool:
        return self.refusal is None

    @property
    def fetches(self) -> bool:
        """Whether this is a prebuilt build to download (when it is not here yet)."""
        return self.usable and self.source == "pinned"

    def to_dict(self, installed: bool) -> dict[str, Any]:
        """``engines.llamacpp`` in the capability report, which every token holder reads: a
        path shows the user's home as ``~``, as every message here does."""
        out: dict[str, Any] = {"installed": installed and self.usable, "source": self.source}
        if self.local is not None:
            out.update(path=shown(self.local.path), backend=self.local.backend)
        elif self.path is not None:
            out["path"] = shown(self.path)
        if self.build is not None:
            out.update(backend=self.build.backend, tag=self.build.tag)
        if self.refusal is not None:
            out.update(reason_code=self.refusal.reason_code, reason=self.refusal.reason)
        return out


class LlamaServers:
    """Chooses the llama-server for each backend (see the module docstring)."""

    def __init__(self, builds: LlamaCppBuilds, host: Host, configured: str = "",
                 check: Optional[LlamaServerCheck] = None) -> None:
        self.builds = builds
        self.host = host
        #: ``[managed] llamacpp_binary``: the operator's own server, or "".
        self.configured = configured
        self.check = check or DEFAULT_CHECK

    def choose(self, backend: str) -> LlamaServerChoice:
        if self.configured:
            return self._configured(backend)
        build = self.builds.find(self.host, backend)
        if build is None:
            return LlamaServerChoice(backend, refusal=Support.refused(
                Reason.NO_BUILD, f"No llama.cpp {backend} build is pinned for "
                f"{self.host.system} on {self.host.arch}."))
        shortfall = build.runtime_shortfall(self.host)
        refusal = Support.refused(Reason.GLIBC_TOO_OLD, shortfall) if shortfall else None
        return LlamaServerChoice(backend, "pinned", build=build, refusal=refusal)

    def _configured(self, backend: str) -> LlamaServerChoice:
        path = Path(self.configured)
        try:
            local = self.check.inspect(path)
        except EngineUnusable as exc:
            return LlamaServerChoice(backend, "local", path=path, refusal=Support.refused(
                exc.reason_code, f"The llama-server set for this home cannot run: {exc}. Fix "
                "it, or set another (init --llamacpp-binary PATH, \"\" for the prebuilt build)."))
        return LlamaServerChoice(backend, "local", local=local)
