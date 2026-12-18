"""The single-process shape of the data plane: ``[gateway] workers = 1`` (D27).

    process.py  SingleProcessGateway: one process serves, routes, admits and coordinates
"""

from omnia_infer.server.bootstrap.gateway.single.process import SingleProcessGateway

__all__ = ["SingleProcessGateway"]
