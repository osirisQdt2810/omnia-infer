"""The router's filters, each registered under its module's name (``@register_filter``).

    free_slot.py  FreeSlotFilter: those with a free slot, if any has
    balanced.py   BalancedFilter: none loaded more than a slack above the least loaded
"""

from omnia_infer.router.filters.balanced.filter import BalancedFilter
from omnia_infer.router.filters.free_slot.filter import FreeSlotFilter

__all__ = ["BalancedFilter", "FreeSlotFilter"]
