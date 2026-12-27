"""``GatewayWorker``: what a gateway worker is to the supervisor that runs N of them (D28, D44).

Every implementation speaks one contract, ``contracts/omnia/gateway/v1/PROCESS.md``, so the
supervisor's fleet (``GatewayWorkers``) runs each alike:

- **start**: the worker's process is started with :meth:`GatewayWorker.command_line` (its
  executable, then ``gateway --worker-id ... --channel ... --listen-fd``), the run's secret in
  its environment; it says ``Hello``, is welcomed, and reports ``Ready``;
- **health**: it answers the supervisor's ``Ping``; one that misses them for 5 s is fenced and
  killed, then started again;
- **stop**: told to ``Drain``, it stops accepting, finishes what it holds and says ``Bye``;
- **recycle**: a new worker is started beside it, then it is drained.

So what an implementation decides is what runs (its executable) and whether it can run here
(:meth:`GatewayWorker.prepare`); the rest is the protocol's.

Holds: ``GatewayWorker``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

if TYPE_CHECKING:
    from omnia_infer.gateway.workers.fleet import GatewayWorkerSpec


#: The run's secret, in a worker's environment.
SECRET_ENV = "OMNIA_INFER_GATEWAY_SECRET"
#: A JSON argv prefix a supervisor starts workers with instead of its own Python (test only;
#: read by ``GatewayWorkerSelector``, which decides the workers' implementation).
COMMAND_ENV = "OMNIA_INFER_GATEWAY_COMMAND"


class GatewayWorker(ABC):
    """One implementation of the gateway worker process."""

    #: Its name, as ``[gateway] worker`` and ``OMNIA_INFER_GATEWAY_WORKER`` spell it.
    implementation: ClassVar[str]

    def prepare(self) -> None:  # noqa: B027 - a hook: most implementations have nothing to do
        """Make the executable ready to start, before the first worker is (a download, say);
        nothing to do by default.

        Raises:
            ConfigError: it cannot be had here.
        """

    @abstractmethod
    def executable(self) -> list[str]:
        """The argv the worker's command line begins with, before ``gateway``."""

    def command_line(self, spec: "GatewayWorkerSpec", *, channel: str, control: str,
                     admin: str, home: Path, fd: Optional[int]) -> list[str]:
        """The argv that starts ``spec``'s worker: :meth:`executable`, then the ``gateway``
        command's options (``PROCESS.md``). No secret: that goes in the environment."""
        argv = [*self.executable(), "gateway", "--worker-id", spec.worker_id, "--channel", channel,
                "--control", control, "--admin", admin, "--home", str(home)]
        if fd is not None:
            argv += ["--listen-fd", str(fd)]
        return argv
