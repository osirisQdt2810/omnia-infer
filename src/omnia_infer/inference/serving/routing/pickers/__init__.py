"""The router's pickers, each registered under its module's name (``@register_picker``).

    max_score.py    MaxScorePicker: the highest weighted total, ties to the first
    round_robin.py  RoundRobinPicker: each in turn, scores unused
"""

from omnia_infer.inference.serving.routing.pickers.max_score import MaxScorePicker
from omnia_infer.inference.serving.routing.pickers.round_robin import RoundRobinPicker

__all__ = ["MaxScorePicker", "RoundRobinPicker"]
