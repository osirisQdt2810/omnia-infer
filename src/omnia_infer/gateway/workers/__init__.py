"""The gateway worker's implementations (1.1, D44): one contract, ``PROCESS.md``, and the
executables that keep it. A multi-process gateway depends only on ``GatewayWorker``, chosen by
``GatewayWorkerSelector``.

    worker.py    GatewayWorker (the ABC): start, health, stop and recycle as PROCESS.md has them;
                 what an implementation decides is its executable and whether it can run
    selector.py  GatewayWorkerSelector: the test command, else OMNIA_INFER_GATEWAY_WORKER, else
                 ``[gateway] worker``; Python whenever the native worker cannot be had
    python/      PythonGatewayWorker (omnia-infer's own, the default and the fallback),
                 CommandGatewayWorker (the executable a test names)
    go/          GoGatewayWorker: the native worker, this platform's pinned build of this version,
                 fetched once and verified
    fleet.py     Starts them, watches them, and replaces one that breaks.
    handoff.py   Lets all of them listen on the same public port.
"""

from omnia_infer.gateway.workers.go import GoGatewayWorker
from omnia_infer.gateway.workers.python import (
    CommandGatewayWorker,
    PythonGatewayWorker,
)
from omnia_infer.gateway.workers.selector import GatewayWorkerSelector
from omnia_infer.gateway.workers.worker import GatewayWorker

__all__ = ["CommandGatewayWorker", "GatewayWorker", "GatewayWorkerSelector", "GoGatewayWorker",
           "PythonGatewayWorker"]
