"""Installing: environments (``prepare``) and weights (a pick's selection job), per model × mode.

    model_installer.py    ModelInstaller: (ModelSpec, mode) -> steps/sizes for prepare and fetch
    engine_installer.py    EngineInstaller: InstallPlan -> an installed EngineEnv
    engine_uninstaller.py   EngineUninstaller: delete an engine's own env
    install_record.py      InstallRecord: engines/<name>/installed.json
    model_library.py       ModelLibrary: state/library.json
    disk_space.py           DiskSpace
    env/                    building and locating one engine's own venv
    fetch/                  downloading what was decided to fetch
    binaries/               unpacking mechanics; an operator's own llama-server
"""

from omnia_infer.install.disk_space import DiskFullError, DiskSpace
from omnia_infer.install.engine_installer import EngineInstaller, LockMissing
from omnia_infer.install.engine_uninstaller import EngineUninstaller
from omnia_infer.install.install_record import EngineInstallEntry, InstallRecord
from omnia_infer.install.model_installer import ModelInstaller
from omnia_infer.install.model_library import LibraryEntry, ModelLibrary

__all__ = ["DiskFullError", "DiskSpace", "EngineInstallEntry", "EngineInstaller",
           "EngineUninstaller", "InstallRecord", "LibraryEntry", "LockMissing", "ModelInstaller",
           "ModelLibrary"]
