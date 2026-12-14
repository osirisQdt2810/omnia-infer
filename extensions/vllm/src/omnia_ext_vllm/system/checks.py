"""Whether the vLLM extension may run here: Linux, a CUDA device, and a vLLM it was tested
with; anything else leaves vLLM's stock build alone.

    SystemChecks  ``run()`` -> why not ("" when it may)
"""

from __future__ import annotations

import sys
from typing import Callable, Optional

from omnia_ext_vllm.patch.guard import VersionGuard
from omnia_ext_vllm.patch.tested import TESTED_WITH


class SystemChecks:
    #: The vLLM versions the extension is tested with (generated from the manifest).
    SUPPORTED = TESTED_WITH["vllm"]

    def __init__(self, guard: Optional[VersionGuard] = None, platform: str = sys.platform,
                 cuda: Optional[Callable[[], bool]] = None) -> None:
        self._guard = guard or VersionGuard(self.SUPPORTED)
        self._platform = platform
        self._cuda = cuda or self._torch_cuda

    def run(self) -> str:
        if not self._platform.startswith("linux"):
            return f"not Linux ({self._platform})"
        version = self._guard.installed()
        if not self._guard.allows(version):
            return (f"vLLM {version or '(none)'} is not a version the extension was tested "
                    f"with ({', '.join(sorted(self._guard.supported))})")
        if not self._cuda():
            return "no CUDA device"
        return ""

    @staticmethod
    def _torch_cuda() -> bool:
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.cuda.is_available())
