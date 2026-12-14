"""The real dispatcher on this machine, for the tests that run kernels (skipped without a
Metal device the declarations admit), and the override that picks the exact kernels."""

from __future__ import annotations

import pytest


def real_dispatcher(override=None):
    from omnia_ext_mlx.system.checks import SystemChecks
    from omnia_kernels.core.dispatch import Dispatcher
    from omnia_kernels.core.registry import OpRegistry

    report = SystemChecks().run()
    if not report.ok or report.device.arch == "any":
        pytest.skip(f"the declarations reject this device: "
                    f"{report.reason or 'its architecture is unknown'}")
    return Dispatcher(OpRegistry.default(), report.device, override=override)


#: ``exact = true``'s choice: the bit-identical implementations of the fused ops that have
#: two, and the stock lm_head (qmv4 has none).
EXACT = {"qkv4": "metal_exact", "qmvadd4": "metal_exact", "qmlp4": "metal_exact",
         "qmv4": "reference"}
