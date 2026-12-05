"""Whether each mode (``cpu``, ``gpu``) can run on this machine, on which backend and on which
llama-server, or why not.

* CPU mode runs wherever a llama-server can run on the CPU: a pinned CPU build for the OS and
  architecture that this machine's glibc can load, or the operator's own
  (:mod:`~omnia_infer.managed.llama_server`).
* GPU mode asks every probe, in priority order, whether its hardware can run a llama-server. The
  first that can is the backend. An NVIDIA GPU that is found but cannot (no driver, a driver too
  old, a glibc too old for the CUDA build) is the answer itself: that mode is not supported, and
  the GPU is never run through another backend instead. Otherwise, when none can, the answer is
  the most useful refusal: hardware that was found with no llama-server that runs (none pinned, a
  glibc older than the build needs, an operator's server that is not there), then hardware found
  but unusable (a missing Vulkan driver, an Intel Mac), then "no GPU".
* Every answer comes from cheap checks (the driver's and glibc's versions, files), never from
  starting a llama-server, and before anything is downloaded.
"""

from __future__ import annotations

from typing import Optional, Sequence

from omnia_infer.devices import DeviceProbe, Host, Reason, Support
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.llama_server import LlamaServerChoice, LlamaServers

#: One probe's answer about its hardware.
Answer = tuple[type[DeviceProbe], Support]


class ModeSupport:
    """The answer for each mode on one host, from its probes and its llama-servers."""

    #: Probes whose hardware, once found, decides GPU mode: an NVIDIA GPU that cannot run the
    #: CUDA build is reported as such, not run through Vulkan in its place.
    NO_SUBSTITUTE = frozenset({"nvidia"})

    def __init__(self, probes: Sequence[type[DeviceProbe]], host: Host, servers: LlamaServers,
                 home: Optional[ManagedHome] = None) -> None:
        #: In priority order.
        self.probes = list(probes)
        self.host = host
        self.servers = servers
        self.home = home

    def support(self, mode: str) -> Support:
        """Whether ``mode`` (``cpu`` or ``gpu``) can run here, on which backend, or why not."""
        if mode == "cpu":
            return self.cpu()
        if mode == "gpu":
            return self.gpu(self.answers())
        raise ValueError(f"no mode {mode!r}; the modes are cpu and gpu")

    def cpu(self) -> Support:
        return self.servers.choose("cpu").refusal or Support.ready("cpu")

    @classmethod
    def gpu(cls, answers: list[Answer]) -> Support:
        """GPU mode's answer, from every GPU probe's (see the module docstring)."""
        for probe, answer in answers:
            if answer.supported or (answer.found and probe.registry_name in cls.NO_SUBSTITUTE):
                return answer
        found = [answer for _probe, answer in answers if answer.found]
        no_build = [answer for answer in found if answer.reason_code in Reason.ENGINE]
        return (no_build or found or [Support.absent()])[0]

    def answers(self) -> list[Answer]:
        """Each GPU probe's answer, refused when no llama-server can run on what it found."""
        return [(probe, self._buildable(answer)) for probe, answer in self.raw_answers()]

    def raw_answers(self) -> list[Answer]:
        """Each GPU probe's answer about its hardware alone, before a llama-server is chosen."""
        return [(probe, probe.support(self.host))
                for probe in self.probes if probe.registry_name != "cpu"]

    def _buildable(self, answer: Support) -> Support:
        """``answer``, refused when no llama-server can run on the backend it found."""
        if answer.supported:
            return self.servers.choose(answer.backend).refusal or answer
        return answer

    def llama_server(self, mode: str,
                     support: Optional[Support] = None) -> Optional[LlamaServerChoice]:
        """The llama-server ``mode`` runs its text models on, or why it has none; None for a GPU
        mode with no usable hardware, which needs no server to say so."""
        support = support or self.support(mode)
        if support.supported:
            return self.servers.choose(support.backend)
        if mode == "cpu":
            return self.servers.choose("cpu")
        for probe, answer in self.raw_answers():
            if answer.supported:
                return self.servers.choose(answer.backend)
            if answer.found and probe.registry_name in self.NO_SUBSTITUTE:
                return None
        return None

    def engine_ready(self, support: Support) -> bool:
        """Whether ``support``'s llama-server is here: the operator's own (there and
        executable), or the pinned build, fetched."""
        if not support.supported:
            return False
        choice = self.servers.choose(support.backend)
        if choice.local is not None:
            return True
        return bool(choice.build and self.home and self.home.has_build(choice.build))

    @staticmethod
    def runs_on(engine: str, mode: str, gpu: Support) -> str:
        """Where a model on ``engine`` runs in ``mode``: ``gpu`` for a text model on any
        supported GPU, and for a speech model only on CUDA (CTranslate2 has no Metal, Vulkan or
        ROCm build)."""
        if mode == "cpu":
            return "cpu"
        if engine == "faster_whisper" and gpu.backend != "cuda":
            return "cpu"
        return "gpu"
