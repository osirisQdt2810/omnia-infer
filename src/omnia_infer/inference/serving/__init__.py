"""Layer 3: running models — gateway-side supervision of worker processes. Never imports
``inference.install``.

    model_manager.py  ModelManager, ModelNotServed: the one façade — model id -> WorkerPool
    replicas/         one model's running copies: Worker, WorkerPool, RequestQueue
    scheduling/       where and when models run: Placement, IdleReaper, ConfigSwap
"""

from omnia_infer.inference.serving.model_manager import ModelManager, ModelNotServed
from omnia_infer.inference.serving.replicas import (
    LocalProcessLauncher,
    PendingRegistration,
    QueueFull,
    RequestQueue,
    Worker,
    WorkerLauncher,
    WorkerPool,
    WorkerStartFailed,
)
from omnia_infer.inference.serving.scheduling import (
    ConfigSwap,
    DrainTimeout,
    EngineBusy,
    IdleReaper,
    Placement,
    Resident,
)

__all__ = ["ConfigSwap", "DrainTimeout", "EngineBusy", "IdleReaper", "LocalProcessLauncher",
           "ModelManager", "ModelNotServed", "PendingRegistration", "Placement", "QueueFull",
           "RequestQueue", "Resident", "Worker", "WorkerLauncher", "WorkerPool",
           "WorkerStartFailed"]
