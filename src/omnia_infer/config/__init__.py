"""The gateway's configuration: where the home is, and the hand-written ``[[models]]`` table.

    reader.py   SectionReader: the ``[[models]]`` reader, every value checked
    home.py     HomeResolver: the folder relative paths, state and downloads live under
    errors.py   ConfigError
    sections/   ModelSpec (``[[models]]``) and ServedModel

The home is ``--home`` or ``OMNIA_INFER_HOME`` where given, and otherwise the repository checkout
the package runs from (see :func:`resolve_home`).
"""

from omnia_infer.config.errors import ConfigError
from omnia_infer.config.home import HOME_ENV, INSTALLED_HOME, ROOT, HomeResolver, resolve_home
from omnia_infer.config.reader import SectionReader
from omnia_infer.config.sections import KINDS, CpuBusyOverride, ModelSpec, ServedModel

__all__ = ["HOME_ENV", "INSTALLED_HOME", "KINDS", "ROOT", "ConfigError", "CpuBusyOverride",
           "HomeResolver", "ModelSpec", "SectionReader", "ServedModel", "resolve_home"]
