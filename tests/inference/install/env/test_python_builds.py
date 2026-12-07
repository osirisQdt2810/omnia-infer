"""``StandalonePythonPins``: one pin per minor version (0.6.1's bug — a single 3.12.16 pin could
not satisfy a 3.13-only engine's requirement at all)."""

from __future__ import annotations

from omnia_infer.inference.engines.requirements import PythonRequirement
from omnia_infer.inference.install.env.python_builds import StandalonePythonPins

_TRIPLE_PLATFORMS = (("macos", "arm64"), ("macos", "x86_64"), ("windows", "x86_64"),
                    ("linux", "x86_64"), ("linux", "arm64"))


def test_minor_versions_are_newest_first():
    assert StandalonePythonPins().minor_versions() == ((3, 13), (3, 12))


def test_best_for_picks_the_minor_the_requirement_narrows_to():
    pins = StandalonePythonPins()
    assert pins.best_for(PythonRequirement((3, 12), (3, 13))) == (3, 12)
    assert pins.best_for(PythonRequirement((3, 13), (3, 14))) == (3, 13)


def test_best_for_prefers_the_newest_when_more_than_one_minor_qualifies():
    pins = StandalonePythonPins()
    assert pins.best_for(PythonRequirement((3, 10))) == (3, 13)


def test_best_for_is_none_when_no_pin_satisfies_the_requirement():
    pins = StandalonePythonPins()
    assert pins.best_for(PythonRequirement((3, 9), (3, 10))) is None
    assert pins.best_for(PythonRequirement((3, 14))) is None


def test_version_string_is_the_full_patch_version_of_each_pin():
    pins = StandalonePythonPins()
    assert pins.version_string((3, 12)) == "3.12.16"
    assert pins.version_string((3, 13)) == "3.13.18"


def test_an_archive_exists_for_every_pin_and_known_platform():
    pins = StandalonePythonPins()
    for minor in pins.minor_versions():
        for os_name, arch in _TRIPLE_PLATFORMS:
            asset = pins.archive_for(minor, os_name, arch)
            assert asset is not None, f"no archive for Python {minor} on {os_name}/{arch}"
            assert asset.size > 0
            assert len(asset.sha256) == 64
            int(asset.sha256, 16)  # a real hex digest, never a placeholder
            assert asset.url.startswith("https://github.com/astral-sh/python-build-standalone/")
            assert pins.version_string(minor) in asset.url


def test_archive_for_is_none_for_an_unknown_platform_or_pin():
    pins = StandalonePythonPins()
    assert pins.archive_for((3, 12), "freebsd", "x86_64") is None
    assert pins.archive_for((3, 9), "linux", "x86_64") is None
