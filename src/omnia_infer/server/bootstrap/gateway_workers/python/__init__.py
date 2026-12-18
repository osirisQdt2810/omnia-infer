"""The gateway workers that need no native binary (0.18).

    interpreter.py  PythonGatewayWorker (omnia-infer's own, run by this interpreter),
                    CommandGatewayWorker (the executable a test names)
"""

from omnia_infer.server.bootstrap.gateway_workers.python.interpreter import (
    CommandGatewayWorker,
    PythonGatewayWorker,
)

__all__ = ["CommandGatewayWorker", "PythonGatewayWorker"]
