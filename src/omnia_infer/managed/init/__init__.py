"""``omnia-infer init``: a managed home's ``config.toml``, from a packaged preset and a selection.

    managed_init.py  ManagedInit: the config for one mode and the models chosen, checked and
                     renamed into place
    selection.py     Selection: a mode, and the pinned models chosen for it
    toml_writer.py   TomlWriter: plain tables written as TOML
"""

from omnia_infer.managed.init.managed_init import ManagedInit
from omnia_infer.managed.init.selection import Selection
from omnia_infer.managed.init.toml_writer import TomlWriter

__all__ = ["ManagedInit", "Selection", "TomlWriter"]
