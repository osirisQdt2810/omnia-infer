"""The real dispatcher on this machine, for the tests that run kernels (skipped without a
Metal device the declarations admit)."""

from __future__ import annotations

import pytest


def real_dispatcher():
    from omnia_ext_mlx.system.checks import SystemChecks
    from omnia_kernels.core.dispatch import Dispatcher
    from omnia_kernels.core.registry import OpRegistry

    report = SystemChecks().run()
    if not report.ok or report.device.arch == "any":
        pytest.skip(f"the declarations reject this device: "
                    f"{report.reason or 'its architecture is unknown'}")
    return Dispatcher(OpRegistry.default(), report.device)
