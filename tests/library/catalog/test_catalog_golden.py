"""The catalog, every engine's install plans and the standalone Python pins, as one golden
snapshot: recorded before 1.1 moved every pin into ``deploy/deps/manifest.toml`` (D39), so the
generated pins modules are proven to give exactly what the hand-written literals gave.

A deliberate pin bump changes this snapshot in the same diff: rerun with
``OMNIA_INFER_UPDATE_GOLDEN=1`` and review the JSON diff.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import os
from collections.abc import Mapping
from pathlib import Path

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.install.env.python_builds import StandalonePythonPins

GOLDEN = Path(__file__).with_name("catalog_golden.json")

#: The four profiles of ``offer/test_availability.py`` (plus its CPU-only Linux).
PROFILES = {
    "mac_m4_16gb": Environment(Platform("macos", "arm64", "metal"),
                               MemoryModel("unified", 16384)),
    "win_rtx3060_12gb": Environment(Platform("windows", "x86_64", "cuda"),
                                    MemoryModel("discrete", 32768, {"gpu0": 12288}),
                                    cuda_driver="12.4"),
    "linux_a5000x8_glibc235": Environment(
        Platform("linux", "x86_64", "cuda"),
        MemoryModel("discrete", 196608, {f"gpu{i}": 24564 for i in range(8)}),
        cuda_driver="12.4", glibc="2.35", shared_gpus=True),
    "linux_cpu_only": Environment(Platform("linux", "x86_64", "cpu"),
                                  MemoryModel("discrete", 32768), glibc="2.39"),
}
_OSES = {"macos": ("arm64", "x86_64"), "windows": ("x86_64",), "linux": ("x86_64", "arm64")}


def plain(value):
    """``value`` as JSON-ready data: a dataclass by its type and fields, a mapping as sorted
    pairs (keys may be enums), an enum by its value."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)
                  if not callable(getattr(value, f.name))}
        return {"type": type(value).__name__, **fields}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Mapping):
        return sorted(([plain(k), plain(v)] for k, v in value.items()), key=json.dumps)
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def _build_env(pattern) -> Environment:
    os_name = pattern.os if pattern.os != "*" else "linux"
    arch = pattern.arch if pattern.arch != "*" else "x86_64"
    accelerator = pattern.accelerator if pattern.accelerator != "*" else "cpu"
    return Environment(Platform(os_name, arch, accelerator), MemoryModel("discrete", 32768))


def snapshot() -> dict:
    """What the catalog and the engines give today, as plain data."""
    plans = {}
    builds = {}
    for name, engine_class in ENGINES.items():
        engine = engine_class()
        plans[name] = {f"{profile}/{mode.value}": plain(engine.requirements(mode, env))
                       for profile, env in PROFILES.items() for mode in Mode}
        builds[name] = [plain(build.plan(_build_env(build.pattern)))
                        for build in engine_class.builds]
    pins = StandalonePythonPins()
    python = {f"{minor[0]}.{minor[1]}/{os_name}/{arch}":
              plain(pins.archive_for(minor, os_name, arch))
              for minor in pins.minor_versions()
              for os_name, arches in _OSES.items() for arch in arches}
    python["versions"] = [pins.version_string(minor) for minor in pins.minor_versions()]
    return {"models": [plain(model) for model in ModelCatalog().models()],
            "plans": plans, "builds": builds, "python": python}


def test_the_catalog_and_install_plans_equal_the_golden():
    current = json.loads(json.dumps(snapshot()))
    if os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n")
    assert current == json.loads(GOLDEN.read_text())
