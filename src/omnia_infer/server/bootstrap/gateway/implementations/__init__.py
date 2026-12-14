"""The gateway worker's implementations (1.1, D44): one contract, ``PROCESS.md``, and the
executables that keep it. A multi-process gateway depends only on ``GatewayWorker``, chosen by
``GatewayWorkerSelector``.

    base.py      GatewayWorker (the ABC): start, health, stop and recycle as PROCESS.md has
                 them; what an implementation decides is its executable and whether it can run
    python.py    PythonGatewayWorker (omnia-infer's own, the default and the fallback),
                 CommandGatewayWorker (the executable a test names)
    go.py        GoGatewayWorker: the native worker, this platform's pinned build of this
                 version, fetched once and verified
    selector.py  GatewayWorkerSelector: the test command, else OMNIA_INFER_GATEWAY_WORKER, else
                 ``[gateway] worker``; Python whenever the native worker cannot be had
"""

from omnia_infer.server.bootstrap.gateway.implementations.base import GatewayWorker
from omnia_infer.server.bootstrap.gateway.implementations.go import GoGatewayWorker
from omnia_infer.server.bootstrap.gateway.implementations.python import (
    CommandGatewayWorker,
    PythonGatewayWorker,
)
from omnia_infer.server.bootstrap.gateway.implementations.selector import GatewayWorkerSelector

__all__ = ["CommandGatewayWorker", "GatewayWorker", "GatewayWorkerSelector", "GoGatewayWorker",
           "PythonGatewayWorker"]
