"""Every engine mode the §1.5 profiles consider ``available`` has a checked-in lock on disk —
caught here, in review, rather than as a Prepare that fails with ``no_lock_for_platform`` on a
learner's machine.

``viet_tts`` (a VCS install with no single resolvable hash, §7) and ``diffusers``' ROCm build are
documented, deliberate exceptions, not gaps this test silently accepts by omission.
"""

from __future__ import annotations

import pytest
from omnia_infer_client.schemas.common import Mode

from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.offer import Availability, AvailabilityResolver, BackendResolver
from omnia_infer.engines import ENGINES
from omnia_infer.engines.requirements import PipLockRequirement
from omnia_infer.install.env.lock_selector import LockSelector
from tests.catalog.test_availability_profiles import (
    linux_a5000x8_glibc235,
    mac_m4_16gb,
    win_rtx3060_12gb,
)

CATALOG = ModelCatalog()
RESOLVER = BackendResolver()
AVAILABILITY = AvailabilityResolver(RESOLVER)
SELECTOR = LockSelector()

#: (engine, os, arch, accelerator) known to have no lock yet, and why.
_KNOWN_GAPS = {
    ("viet_tts", "linux", "x86_64", "cpu"): "VCS install, no single resolvable hash (§7)",
    ("viet_tts", "linux", "x86_64", "cuda"): "VCS install, no single resolvable hash (§7)",
    ("viet_tts", "windows", "x86_64", "cpu"): "VCS install, no single resolvable hash (§7)",
    ("viet_tts", "windows", "x86_64", "cuda"): "VCS install, no single resolvable hash (§7)",
    ("viet_tts", "macos", "arm64", "cpu"): "VCS install, no single resolvable hash (§7)",
}

PROFILES = [mac_m4_16gb(), win_rtx3060_12gb(), linux_a5000x8_glibc235(llamacpp_binary=True)]


def _every_pip_locked_combination() -> list[tuple[str, str, str, str]]:
    """Every ``(engine, os, arch, accelerator)`` the §1.5 profiles resolve to ``available``
    through a ``PipLockRequirement`` step, deduplicated."""
    seen: dict[tuple[str, str, str, str], None] = {}
    for env in PROFILES:
        for model in CATALOG.models():
            for mode in (Mode.CPU, Mode.GPU):
                if AVAILABILITY.resolve(model, mode, env).availability != Availability.AVAILABLE:
                    continue
                variant = RESOLVER.variant(model, mode, env)
                plan = ENGINES.get(variant.engine)().requirements(mode, env)
                for step in plan.steps:
                    if isinstance(step, PipLockRequirement):
                        seen[(step.engine, step.os, step.arch, step.accelerator)] = None
    return sorted(seen)


@pytest.mark.parametrize("engine, os_name, arch, accelerator", _every_pip_locked_combination())
def test_a_lock_exists_for_every_available_pip_engine_mode(engine, os_name, arch, accelerator):
    key = (engine, os_name, arch, accelerator)
    if key in _KNOWN_GAPS:
        pytest.skip(_KNOWN_GAPS[key])
    assert SELECTOR.exists(*key), f"no lock for {key}; run scripts/lock_engines.py {engine}"
