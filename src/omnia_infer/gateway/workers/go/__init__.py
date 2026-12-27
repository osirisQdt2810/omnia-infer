"""The native gateway worker (``native/go/gateway-worker``, 1.1, D44).

    worker.py       Finds or downloads the compiled program, and checks that it is the right one.
    release_kit.py  Takes it out of the kit a release publishes for each platform.
    pins.py         Which kit, which file in it, its size and SHA-256: written by a tool.
"""

from omnia_infer.gateway.workers.go.worker import GoGatewayWorker

__all__ = ["GoGatewayWorker"]
