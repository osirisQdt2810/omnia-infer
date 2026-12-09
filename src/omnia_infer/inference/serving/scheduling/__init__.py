"""Where and when models run: the coordinator's side of the node-agent seam. Reaches
``replicas`` through ``TYPE_CHECKING`` only.

    placement.py    Placement, Seat, Resident, Drainable, SliceDevices, Occupant, EngineBusy:
                    which GPU a replica starts on (packed onto at most ``max_gpus``, room made,
                    a bounded offload), and the turn the loads waiting for one take
    agent_views.py  SliceView, ReplicaView, PoolDrain: what placement reads and orders, backed
                    by a ``NodeAgent``
    idle_reaper.py  IdleReaper: per-device idle timeouts
"""

from omnia_infer.inference.serving.scheduling.agent_views import PoolDrain, ReplicaView, SliceView
from omnia_infer.inference.serving.scheduling.idle_reaper import IdleReaper
from omnia_infer.inference.serving.scheduling.placement import (
    Drainable,
    EngineBusy,
    Occupant,
    Placement,
    Resident,
    Seat,
    SliceDevices,
)

__all__ = ["Drainable", "EngineBusy", "IdleReaper", "Occupant", "Placement", "PoolDrain",
           "ReplicaView", "Resident", "Seat", "SliceDevices", "SliceView"]
