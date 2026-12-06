"""The operator's server-side subcommands (D7): they run over the SAME services the admin API
does, not over HTTP — no running server, no token, is needed to prepare or choose a model.

    job_wait.py          JobWait: poll a Job to its end, printing progress (no card to do it)
    write_lock.py        WriteLock: the SAME HomeLock ``serve`` takes, held for one CLI write
    init_command.py      InitCommand: create/re-initialise a home
    models_command.py    ModelsCommand: list, prepare, fetch, remove
    engines_command.py   EnginesCommand: read-only engine diagnostics
    selection_command.py SelectionCommand: show, set
"""

from omnia_infer.cli.commands.admin.engines_command import EnginesCommand
from omnia_infer.cli.commands.admin.init_command import InitCommand
from omnia_infer.cli.commands.admin.models_command import ModelsCommand
from omnia_infer.cli.commands.admin.selection_command import SelectionCommand

__all__ = ["EnginesCommand", "InitCommand", "ModelsCommand", "SelectionCommand"]
