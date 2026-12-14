"""The data plane's shapes (D27): how requests reach the router and the waiting rooms.

    base.py     Gateway (the ABC): what both shapes do around their server
    single.py   SingleProcessGateway: ``[gateway] workers = 1``, one process (0.17's)
    multi.py    MultiProcessGateway: a supervisor and N gateway worker processes (D28, D29)
    fleet.py    GatewayWorkers, GatewayWorkerSpec: the worker processes, started, watched,
                fenced, restarted and drained
    handoff.py  SharedListener: the public socket, bound once and shared with every worker
    implementations/  GatewayWorker (the ABC) and its implementations, Python and the native
                Go worker (1.1, D44), chosen once by GatewayWorkerSelector
"""

from omnia_infer.server.bootstrap.gateway.base import Gateway
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkers, GatewayWorkerSpec
from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
from omnia_infer.server.bootstrap.gateway.multi import MultiProcessGateway
from omnia_infer.server.bootstrap.gateway.single import SingleProcessGateway

__all__ = ["Gateway", "GatewayWorkerSpec", "GatewayWorkers", "MultiProcessGateway",
           "SharedListener", "SingleProcessGateway"]
