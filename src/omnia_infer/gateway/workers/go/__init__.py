"""The native gateway worker (``native/go/gateway-worker``, 1.1, D44).

    worker.py  Finds or downloads the compiled program, and checks that it is the right one.
"""

from omnia_infer.gateway.workers.go.worker import GoGatewayWorker

__all__ = ["GoGatewayWorker"]
