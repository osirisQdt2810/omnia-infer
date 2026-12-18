"""The data plane's shapes (D27): how requests reach the router and the waiting rooms.

    shape.py    Gateway (the ABC): what both shapes do around their server
    fleet.py    GatewayWorkers, GatewayWorkerSpec: the worker processes, started, watched,
                fenced, restarted and drained
    handoff.py  SharedListener: the public socket, bound once and shared with every worker
    single/     SingleProcessGateway: ``[gateway] workers = 1``, one process (0.17's)
    multi/      MultiProcessGateway: a supervisor and N gateway worker processes (D28, D29)

What a worker process is, and its implementations, is ``server/bootstrap/gateway_workers/``.
"""

from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkers, GatewayWorkerSpec
from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
from omnia_infer.server.bootstrap.gateway.multi import MultiProcessGateway
from omnia_infer.server.bootstrap.gateway.shape import Gateway
from omnia_infer.server.bootstrap.gateway.single import SingleProcessGateway

__all__ = ["Gateway", "GatewayWorkerSpec", "GatewayWorkers", "MultiProcessGateway",
           "SharedListener", "SingleProcessGateway"]
