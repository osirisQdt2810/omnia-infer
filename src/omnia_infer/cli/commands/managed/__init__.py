"""The commands that set up and fill a managed home.

    init_command.py          InitCommand: ``init``, the home's config
    engines_command.py       EnginesCommand: ``engines fetch llamacpp|cuda-libs``
    capabilities_command.py  CapabilitiesCommand: ``capabilities [--json]``
    fetch_report.py          FetchReport: a fetch's progress and end as JSON lines
"""

from omnia_infer.cli.commands.managed.capabilities_command import CapabilitiesCommand
from omnia_infer.cli.commands.managed.engines_command import EnginesCommand
from omnia_infer.cli.commands.managed.fetch_report import FetchReport
from omnia_infer.cli.commands.managed.init_command import InitCommand

__all__ = ["CapabilitiesCommand", "EnginesCommand", "FetchReport", "InitCommand"]
