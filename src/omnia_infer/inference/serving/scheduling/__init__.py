"""Where and when models run. Reaches ``replicas`` through ``TYPE_CHECKING`` only.

    placement.py    Placement, Resident, EngineBusy: device choice and turn-taking, per replica
    idle_reaper.py  IdleReaper: per-device idle timeouts
    config_swap.py  ConfigSwap, DrainTimeout: drain in-flight requests, then swap
"""

from omnia_infer.inference.serving.scheduling.config_swap import ConfigSwap, DrainTimeout
from omnia_infer.inference.serving.scheduling.idle_reaper import IdleReaper
from omnia_infer.inference.serving.scheduling.placement import EngineBusy, Placement, Resident

__all__ = ["ConfigSwap", "DrainTimeout", "EngineBusy", "IdleReaper", "Placement", "Resident"]
