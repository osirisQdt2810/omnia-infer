"""Layer 3: running models — gateway-side supervision of worker processes. Never imports
``inference.install``.

    model_manager.py  ModelManager: the one façade — ModelRef (a model in a mode) -> WorkerPool,
                      and the coordinator over the node agent; Occupancy: a pool's load, as the
                      gateway counts it
    metrics.py        ServingMetrics, RefMeter: the waits, loads and placements it records;
                      RouteTableMetrics: the route table's watches
    publisher.py      RoutePublisher: the route table (D20), built live from the pools
    replicas/         one model's running copies: Worker, WorkerPool, RequestQueue
    routing/          choosing a replica per request: Router (filters, scorers, a picker),
                      its affinity memory, Saturated; RouteChooser over the route table's row
    scheduling/       where and when models run: Placement, IdleReaper; SliceView,
                      ReplicaView, PoolDrain (placement over a NodeAgent)
"""

from omnia_infer.inference.serving.metrics import RouteTableMetrics, ServingMetrics
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.publisher import RoutePublisher
from omnia_infer.inference.serving.replicas import (
    LoadTimeout,
    LocalProcessLauncher,
    PendingRegistration,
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

__all__ = ["Drainable", "EngineBusy", "IdleReaper", "LoadTimeout", "LocalProcessLauncher",
           "ModelManager", "PendingRegistration", "Placement", "QueueFull", "RequestQueue",
           "Resident", "RoutePublisher", "RouteTableMetrics", "Router", "Saturated", "Seat",
           "ServingMetrics", "Worker", "WorkerLauncher", "WorkerPool", "WorkerStartFailed"]
