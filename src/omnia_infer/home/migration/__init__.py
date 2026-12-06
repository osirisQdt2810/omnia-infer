"""An existing 0.3/0.4/0.5 home onto the 0.6 layout (§2.9).

    legacy_home.py        LegacyHome: reads a pre-0.6 home's config.toml and its own files
    home_migration_v05.py HomeMigrationV05: runs the migration once, offline, idempotent

Run on the first ``serve``/``init`` of an existing home (:class:`~omnia_infer.bootstrap.
server_runner.ServerRunner`, ``cli/commands/admin/init_command.py``), after ``HomeLock``: the
selection, the llama.cpp build already on disk (adopted as an operator binary, D7), and a
faster-whisper install beside the gateway's own interpreter (0.5's ``[stt]`` extra) all carry
forward without a download. A hand-config's own ``configs/*.toml`` is untouched — it never has
a ``[managed]`` table "0.6 was written for", so it is never mistaken for one.
"""

from omnia_infer.home.migration.home_migration_v05 import HomeMigrationV05
from omnia_infer.home.migration.legacy_home import LegacyHome

__all__ = ["HomeMigrationV05", "LegacyHome"]
