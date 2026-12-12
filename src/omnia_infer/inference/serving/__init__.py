"""Layer 3: running models — gateway-side supervision of worker processes. Never imports
``inference.install``.

    model_manager.py  ModelManager: the one façade — ModelRef (a model in a mode) -> WorkerPool,
                      and the coordinator over the node agent; Occupancy: a pool's load, as the
                      gateway counts it
    metrics.py        ServingMetrics, RefMeter: the waits, loads and placements it records;
                      RouteTableMetrics: the route table's watches; QuotaLeaseMetrics: the
                      quota ledger's leases; KvMetrics: the KV events applied
    kv_feed.py        KvFeed: the engines' KV events (``omnia.kv.v1``, D25) applied to the
                      pools' routers
    ledger.py         QuotaLedger, TenantUsage: every tenant's allowances, leased to the
                      gateways (D24), and their usage per UTC day
    publisher.py      RoutePublisher: the route table (D20), built live from the pools
    broker.py         AdmissionBroker, Ticket: gateway workers' requests admitted through the
                      pools, centrally (0.18, D29)
    quota/            tenants' quotas on the gateway's side: QuotaGate, the quota.v1 messages
    replicas/         one model's running copies: Worker, WorkerPool, RequestQueue
    routing/          choosing a replica per request: Router (filters, scorers, a picker),
                      its affinity memory, Saturated; RouteChooser over the route table's row
    scheduling/       where and when models run: Placement, IdleReaper; SliceView,
                      ReplicaView, PoolDrain (placement over a NodeAgent)
    prompts/          a prompt's tokens for precise routing (D31): EngineTokenizer (the
                      engine's /tokenize)
    gateway/          a gateway worker process's side (0.18): the omnia.gateway.v1 messages,
                      its links to the supervisor (never the coordinator itself, L15)
"""

from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.ledger import QuotaLedger, TenantUsage
from omnia_infer.inference.serving.metrics import (
    KvMetrics,
    QuotaLeaseMetrics,
    RouteTableMetrics,
    ServingMetrics,
)
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.publisher import RoutePublisher
from omnia_infer.inference.serving.replicas import (
    LoadTimeout,
    LocalProcessLauncher,
    QueueFull,
    RequestQueue,
    Worker,
    WorkerLauncher,
    WorkerPool,
    WorkerStartFailed,
)
from omnia_infer.inference.serving.routing import Router, Saturated
from omnia_infer.inference.serving.scheduling import (
    Drainable,
    EngineBusy,
    IdleReaper,
    Placement,
    Resident,
    Seat,
)

__all__ = ["Drainable", "EngineBusy", "IdleReaper", "KvFeed", "KvMetrics", "LoadTimeout",
           "LocalProcessLauncher", "ModelManager", "Placement",
           "QueueFull", "QuotaLeaseMetrics", "QuotaLedger", "RequestQueue", "Resident",
           "RoutePublisher", "RouteTableMetrics", "Router", "Saturated", "Seat",
           "ServingMetrics", "TenantUsage", "Worker", "WorkerLauncher", "WorkerPool",
           "WorkerStartFailed"]
