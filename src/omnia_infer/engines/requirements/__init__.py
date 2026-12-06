"""What an engine needs installed, per mode — value objects, nothing that touches a venv.

    requirement.py   Requirement (ABC): size_mib, describe()
    pip_lock.py       PipLockRequirement: a hashed lock file for (engine, platform, accel)
    binary_asset.py   BinaryRequirement: a pinned archive (a llama.cpp build)
    gpu_libs.py       GpuLibsRequirement: cuBLAS/cudart wheels (CUDA only)
    python_range.py   PythonRequirement: the interpreter range the env needs
    install_plan.py   InstallPlan: an ordered tuple of Requirements, total size
"""

from omnia_infer.engines.requirements.binary_asset import BinaryRequirement
from omnia_infer.engines.requirements.gpu_libs import GpuLibsRequirement
from omnia_infer.engines.requirements.install_plan import InstallPlan
from omnia_infer.engines.requirements.pip_lock import PipLockRequirement
from omnia_infer.engines.requirements.python_range import PythonRequirement
from omnia_infer.engines.requirements.requirement import Requirement

__all__ = ["BinaryRequirement", "GpuLibsRequirement", "InstallPlan", "PipLockRequirement",
           "PythonRequirement", "Requirement"]
