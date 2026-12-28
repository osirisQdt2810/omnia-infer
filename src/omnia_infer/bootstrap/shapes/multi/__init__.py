"""The multi-process shape of the data plane: a supervisor and N gateway workers (D27-D30).

    gateway.py  Runs the coordinator and starts the gateway processes.
"""

from omnia_infer.bootstrap.shapes.multi.gateway import MultiProcessGateway

__all__ = ["MultiProcessGateway"]
