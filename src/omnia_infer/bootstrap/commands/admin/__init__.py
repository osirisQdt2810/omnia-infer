"""The operator's server-side subcommands (D7): they run over the SAME services the admin API
does, not over HTTP — no running server, no token, is needed to prepare or fetch a model.

    init.py         InitCommand: create/re-initialise a home
    models.py       ModelsCommand: list, prepare, fetch, remove
    engines.py      EnginesCommand: read-only engine diagnostics
    home_write.py   WriteLock, JobWait: one CLI write under the gateway's own lock, and waiting
                    for its job to end
"""

from omnia_infer.bootstrap.commands.admin.engines.command import EnginesCommand
from omnia_infer.bootstrap.commands.admin.home_write import JobWait, WriteLock
from omnia_infer.bootstrap.commands.admin.init.command import InitCommand
from omnia_infer.bootstrap.commands.admin.models.command import ModelsCommand

__all__ = ["EnginesCommand", "InitCommand", "JobWait", "ModelsCommand", "WriteLock"]
