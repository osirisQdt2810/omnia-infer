"""Which ``llama-server`` runs a managed home's llama.cpp models on each backend.

For each backend it is one of two, never a fallback from one to the other:

1. the operator's own, set explicitly with ``init --llamacpp-binary PATH`` (``[managed]
   llamacpp_binary``): used as it is, and never replaced by a prebuilt build;
2. otherwise the pinned prebuilt build, unless this Linux's glibc or libstdc++ is older than it
   needs: the backend then has none (``glibc_too_old``), and nothing is downloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from omnia_infer.devices import Host, Reason, Support
from omnia_infer.managed.llama_server import llama_server_check
from omnia_infer.managed.llama_server.llama_server_check import EngineUnusable, LlamaServerCheck
from omnia_infer.managed.llama_server.llama_server_choice import LlamaServerChoice
from omnia_infer.managed.pins import LlamaCppBuilds


class LlamaServers:
    """Chooses the llama-server for each backend (see the module docstring)."""

    def __init__(self, builds: LlamaCppBuilds, host: Host, configured: str = "",
                 check: Optional[LlamaServerCheck] = None) -> None:
        self.builds = builds
        self.host = host
        #: ``[managed] llamacpp_binary``: the operator's own server, or "".
        self.configured = configured
        # Looked up as it is built: the one check every report shares (or a test's own).
        self.check = check or llama_server_check.DEFAULT_CHECK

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
