"""The multi-process shape of the data plane: a supervisor and N gateway workers (D27-D30).

    supervisor.py  MultiProcessGateway: the coordinator, the gateway channel and the fleet
"""

from omnia_infer.server.bootstrap.gateway.multi.supervisor import MultiProcessGateway

__all__ = ["MultiProcessGateway"]
