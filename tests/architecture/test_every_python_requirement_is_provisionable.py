"""Network-free, GPU-free: every engine build that declares a ``PythonRequirement`` must be
satisfiable by a PINNED standalone build if no host interpreter in range exists — mlx is the
engine this misses the §1.5 profiles (``tests/architecture/test_every_engine_has_locks_for_its_
supported_modes.py``'s own enumeration never resolves to it, since no profile there picks it
over llama.cpp), so this checks every registered engine's every declared build directly instead.

0.6.1's bug: ``StandalonePythonPins`` pinned exactly one Python (3.12.16); a build whose own
lock needed a different minor (3.13) had NOTHING to fall back to at all once no host matched,
and pip was left to fail with an opaque exit code.
"""

from __future__ import annotations

from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import PythonRequirement
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.install.env.python_builds import StandalonePythonPins

#: One throwaway Environment per build's own plan call — every ``_plan``/``_cpu_plan``/
#: ``_gpu_plan`` in the codebase reads only ``env.platform`` to pick a lock file's own name, so
#: any platform is safe to probe every build with (its ``PythonRequirement``, if any, never
#: varies by platform).
_PROBE_ENVIRONMENTS = (
    Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768)),
    Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384)),
    Environment(Platform("windows", "x86_64", "cuda"), MemoryModel("discrete", 32768)),
)


def _every_declared_python_requirement():
    """Every ``(engine name, PythonRequirement)`` any registered engine's any build declares,
    across every platform pattern (deduplicated by identity: every engine here reuses one
    module-level ``PythonRequirement`` constant across its builds)."""
    seen: dict[int, tuple[str, PythonRequirement]] = {}
    for name, engine_cls in ENGINES.items():
        engine = engine_cls()
        for build in engine.builds:
            for env in _PROBE_ENVIRONMENTS:
                for step in build.plan(env).steps:
                    if isinstance(step, PythonRequirement):
                        seen[id(step)] = (name, step)
    return sorted(seen.values(), key=lambda pair: (pair[0], pair[1].minimum))


def test_every_declared_python_requirement_is_satisfied_by_some_pinned_standalone_build():
    pins = StandalonePythonPins()
    declared = _every_declared_python_requirement()
    assert declared, "no engine declared a PythonRequirement; this test checks nothing"
    for engine_name, requirement in declared:
        assert pins.best_for(requirement) is not None, (
            f"{engine_name}'s PythonRequirement ({requirement.minimum}..{requirement.maximum}) "
            f"is satisfied by no pinned standalone build; PythonProvisioner would have nothing "
            f"to fall back to when no host interpreter is in range")
