"""The native gateway worker (``native/go/gateway-worker``, 1.1, D44).

    binary.py  GoGatewayWorker: this platform's pinned build, fetched once and verified
"""

from omnia_infer.server.bootstrap.gateway_workers.go.binary import GoGatewayWorker

__all__ = ["GoGatewayWorker"]
