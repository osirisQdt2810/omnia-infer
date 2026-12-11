"""The data plane's shapes (D27): how requests reach the router and the waiting rooms.

    base.py    Gateway (the ABC), StdinWatch: what both shapes do around their server
    single.py  SingleProcessGateway: ``[gateway] workers = 1``, one process (0.17's)
"""

from omnia_infer.server.bootstrap.gateway.base import Gateway, StdinWatch
from omnia_infer.server.bootstrap.gateway.single import SingleProcessGateway

__all__ = ["Gateway", "SingleProcessGateway", "StdinWatch"]
