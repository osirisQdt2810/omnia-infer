"""The gateway side of a multi-process gateway (0.18, D27-D30): what a gateway worker process
runs between its socket and the supervisor. Never the coordinator (L15): it reaches it only
through the gateway channel, the route table and the quota leases.

    messages.py   the omnia.gateway.v1 messages (Frame and its members), GATEWAY_WIRE
    frames.py     HotFrames: the per-request frames written and read by hand, byte for byte
                  as GATEWAY_WIRE (0.19, Q14)
    channel.py    AdmissionChannel, ChannelLost, NotRegistered, RemoteFailure,
                  SupervisorFailure: its stream to the supervisor (admit, release, resolve,
                  ensure; pings, metrics pulls, drain)
    links.py      WatchedRouteTable, LeasedQuotaSource: the route table it watches and the
                  quota ledger it leases from, on the supervisor's control listener
    sender.py     ReplicaSender, NotDelivered: each admitted request sent to its engine (or a
                  node's proxy) from the worker itself (D3)
    forwarder.py  BrokeredForwarder, GrantHandle: its Forwarder: read, admit (the prompt sent
                  with it, 0.19), send, release, resend
    relay.py      SupervisorRelay: every request it does not serve, passed on to the
                  supervisor's own app
"""

from omnia_infer.inference.serving.gateway.channel import (
    AdmissionChannel,
    ChannelLost,
    NotRegistered,
    RemoteFailure,
    SupervisorFailure,
)
from omnia_infer.inference.serving.gateway.forwarder import BrokeredForwarder, GrantHandle
from omnia_infer.inference.serving.gateway.frames import HotFrames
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
from omnia_infer.inference.serving.gateway.relay import SupervisorRelay
from omnia_infer.inference.serving.gateway.sender import NotDelivered, ReplicaSender

__all__ = ["GATEWAY_PROTOCOL", "GATEWAY_WIRE", "AdmissionChannel", "Admit", "Admitted",
           "BrokeredForwarder", "ChannelLost", "Failure", "FlowTerms", "Frame", "GrantHandle",
           "HotFrames", "LeasedQuotaSource", "NotDelivered", "NotRegistered", "Outcome",
           "RefusalReason", "Refused", "RemoteFailure", "ReplicaSender", "RouteDigest",
           "SupervisorFailure", "SupervisorRelay", "WatchedRouteTable", "Welcome"]
