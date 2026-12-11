"""The gateway side of a multi-process gateway (0.18, D27-D30): what a gateway worker process
runs between its socket and the supervisor. Never the coordinator (L15): it reaches it only
through the gateway channel, the route table and the quota leases.

    messages.py   the omnia.gateway.v1 messages (Frame and its members), GATEWAY_WIRE
    links.py      WatchedRouteTable, LeasedQuotaSource: the route table it watches and the
                  quota ledger it leases from, on the supervisor's control listener
"""

from omnia_infer.inference.serving.gateway.links import LeasedQuotaSource, WatchedRouteTable
from omnia_infer.inference.serving.gateway.messages import (
    GATEWAY_PROTOCOL,
    GATEWAY_WIRE,
    Admit,
    Admitted,
    Failure,
    FlowTerms,
    Frame,
    Outcome,
    RefusalReason,
    Refused,
    RouteDigest,
    Welcome,
)

__all__ = ["GATEWAY_PROTOCOL", "GATEWAY_WIRE", "Admit", "Admitted", "Failure", "FlowTerms",
           "Frame", "LeasedQuotaSource", "Outcome", "RefusalReason", "Refused", "RouteDigest",
           "WatchedRouteTable", "Welcome"]
