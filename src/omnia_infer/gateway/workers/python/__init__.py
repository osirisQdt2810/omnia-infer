"""The gateway workers that need no native binary (0.18).

    worker.py  Starts it with the Python that runs the server.
"""

from omnia_infer.gateway.workers.python.worker import (
    CommandGatewayWorker,
    PythonGatewayWorker,
)

__all__ = ["CommandGatewayWorker", "PythonGatewayWorker"]
