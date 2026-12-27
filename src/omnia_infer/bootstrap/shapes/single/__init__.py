"""The single-process shape of the data plane: ``[gateway] workers = 1`` (D27).

    gateway.py  Runs that one process.
"""

from omnia_infer.bootstrap.shapes.single.gateway import SingleProcessGateway

__all__ = ["SingleProcessGateway"]
