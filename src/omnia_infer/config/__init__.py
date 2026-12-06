"""The gateway's configuration: one TOML file read into typed, checked objects.

    app.py      AppConfig: the whole file, loaded and checked as one
    reader.py   SectionReader: each table read and every value checked
    home.py     HomeResolver: the folder relative paths, state and downloads live under
    errors.py   ConfigError
    sections/   the tables themselves: server, paths, devices, models, managed

Relative paths resolve against the deployment's HOME, not the working directory. The home is
``--home`` or ``OMNIA_INFER_HOME`` where given (``OMNIA_LLM_HOME``, the 0.3 name, is still read),
and otherwise the repository checkout the package runs from (see :func:`resolve_home`).
"""

from omnia_infer.config.app import AppConfig
from omnia_infer.config.errors import ConfigError
from omnia_infer.config.home import (
    HOME_ENV,
    INSTALLED_HOME,
    LEGACY_HOME_ENV,
    LEGACY_INSTALLED_HOME,
    ROOT,
    HomeResolver,
    resolve_home,
)
from omnia_infer.config.reader import SectionReader
from omnia_infer.config.sections import (
    KINDS,
    MODES,
    CpuBusyOverride,
    DevicesConfig,
    ManagedConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServedModel,
    ServerConfig,
)

__all__ = ["HOME_ENV", "INSTALLED_HOME", "KINDS", "LEGACY_HOME_ENV", "LEGACY_INSTALLED_HOME",
           "MODES", "ROOT", "AppConfig", "ConfigError", "CpuBusyOverride", "DevicesConfig",
           "HomeResolver", "ManagedConfig", "ModelChoice", "ModelSpec", "PathsConfig",
           "SectionReader", "ServedModel", "ServerConfig", "resolve_home"]
