"""Where and when models run. Reaches ``replicas`` through ``TYPE_CHECKING`` only.

    placement.py    Placement, Seat, Resident, Drainable, EngineBusy: which GPU a replica starts
                    on (packed onto at most ``max_gpus``, room made, a bounded offload), and the
                    turn the loads waiting for one take
    idle_reaper.py  IdleReaper: per-device idle timeouts
"""

from omnia_infer.inference.serving.scheduling.idle_reaper import IdleReaper
from omnia_infer.inference.serving.scheduling.placement import (
    Drainable,
    EngineBusy,
    Placement,
    Resident,
    Seat,
)

__all__ = ["Drainable", "EngineBusy", "IdleReaper", "Placement", "Resident", "Seat"]
