"""Every engine mode the §1.5 profiles consider ``available`` has a checked-in lock on disk —
caught here, in review, rather than as a Prepare that fails with ``no_lock_for_platform`` on a
learner's machine.

``viet_tts`` (a VCS install with no single resolvable hash, §7) and ``diffusers``' ROCm build are
documented, deliberate exceptions, not gaps this test silently accepts by omission.

Also here: every such lock was resolved by ``scripts/lock_engines.py`` for one exact Python
(``uv pip compile --python-version``, read back from the lock's own header) — the engine must
declare a ``PythonRequirement`` that THIS version satisfies and that neither neighbouring minor
does, or a gateway running any other interpreter hands it straight to pip, which fails with an
opaque exit code (0.6.1's own bug, closed here for good as a review-time failure instead).
"""

from __future__ import annotations

import re
from typing import Optional

import pytest
from omnia_infer_client.schemas.common import Mode

from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.offer import Availability, AvailabilityResolver, BackendResolver
from omnia_infer.engines import ENGINES
from omnia_infer.engines.requirements import PipLockRequirement, PythonRequirement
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

_PythonLockKey = tuple[str, str, str, str]


def _resolved_pip_lock_steps():
    """``(PipLockRequirement, its install plan's own PythonRequirement or None)`` for every
    engine mode the §1.5 profiles resolve to ``available``."""
    for env in PROFILES:
        for model in CATALOG.models():
            for mode in (Mode.CPU, Mode.GPU):
                if AVAILABILITY.resolve(model, mode, env).availability != Availability.AVAILABLE:
                    continue
                variant = RESOLVER.variant(model, mode, env)
                plan = ENGINES.get(variant.engine)().requirements(mode, env)
                python_requirement = next(
                    (step for step in plan.steps if isinstance(step, PythonRequirement)), None)
                for step in plan.steps:
                    if isinstance(step, PipLockRequirement):
                        yield step, python_requirement


def _every_pip_locked_combination() -> list[_PythonLockKey]:
    """Every ``(engine, os, arch, accelerator)`` the §1.5 profiles resolve to ``available``
    through a ``PipLockRequirement`` step, deduplicated."""
    seen: dict[_PythonLockKey, None] = {}
    for step, _python_requirement in _resolved_pip_lock_steps():
        seen[(step.engine, step.os, step.arch, step.accelerator)] = None
    return sorted(seen)


def _python_requirement_by_combination() -> dict[_PythonLockKey, Optional[PythonRequirement]]:
    """The same combinations, each paired with whatever ``PythonRequirement`` sits alongside
    its ``PipLockRequirement`` in the same install plan (None when there is none)."""
    seen: dict[_PythonLockKey, Optional[PythonRequirement]] = {}
    for step, python_requirement in _resolved_pip_lock_steps():
        seen[(step.engine, step.os, step.arch, step.accelerator)] = python_requirement
    return seen


_PYTHON_REQUIREMENTS = _python_requirement_by_combination()
_LOCK_PYTHON_VERSION_RE = re.compile(r"--python-version (\d+)\.(\d+)")


def _lock_python_version(key: _PythonLockKey) -> tuple[int, int]:
    """The exact Python ``scripts/lock_engines.py`` resolved this lock for, read from its own
    checked-in ``uv pip compile`` header (never assumed)."""
    header = SELECTOR.path_for(*key).read_text(encoding="utf-8").splitlines()[1]
    major, minor = _LOCK_PYTHON_VERSION_RE.search(header).groups()
    return int(major), int(minor)


@pytest.mark.parametrize("engine, os_name, arch, accelerator", _every_pip_locked_combination())
def test_a_lock_exists_for_every_available_pip_engine_mode(engine, os_name, arch, accelerator):
    key = (engine, os_name, arch, accelerator)
    if key in _KNOWN_GAPS:
        pytest.skip(_KNOWN_GAPS[key])
    assert SELECTOR.exists(*key), f"no lock for {key}; run scripts/lock_engines.py {engine}"


@pytest.mark.parametrize("engine, os_name, arch, accelerator", _every_pip_locked_combination())
def test_the_python_requirement_matches_its_locks_own_python(engine, os_name, arch, accelerator):
    key = (engine, os_name, arch, accelerator)
    if key in _KNOWN_GAPS:
        pytest.skip(_KNOWN_GAPS[key])
    major, minor = _lock_python_version(key)
    requirement = _PYTHON_REQUIREMENTS[key]
    assert requirement is not None, (
        f"{engine} declares no PythonRequirement, but its lock was resolved for Python "
        f"{major}.{minor} (its own 'uv pip compile --python-version'); a gateway running any "
        f"other interpreter hands it straight to pip, which fails with an opaque exit code")
    assert requirement.satisfied_by((major, minor)), (
        f"{engine}'s PythonRequirement does not accept {major}.{minor}, its own lock's Python")
    assert not requirement.satisfied_by((major, minor - 1)), (
        f"{engine}'s PythonRequirement accepts {major}.{minor - 1}, a neighbour its lock was "
        f"never resolved for")
    assert not requirement.satisfied_by((major, minor + 1)), (
        f"{engine}'s PythonRequirement accepts {major}.{minor + 1}, a neighbour its lock was "
        f"never resolved for")
