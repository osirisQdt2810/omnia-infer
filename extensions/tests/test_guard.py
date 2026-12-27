"""``VersionGuard``: the tested versions are the extension's own (``extension.toml``); anything
else, or a package that is not installed, is refused."""

from __future__ import annotations

from importlib import metadata

from omnia_ext.guard import VersionGuard


def test_the_tested_versions_are_the_extension_s():
    assert VersionGuard.of("mlx", "mlx-lm").tested and VersionGuard.of("mlx", "mlx").tested
    assert VersionGuard.of("mlx", "another").tested == frozenset()


def test_only_a_tested_version_is_allowed():
    guard = VersionGuard("mlx-lm", frozenset({"1.0"}))

    assert guard.allows("1.0") and guard.allows("1.0+cu126")
    assert not guard.allows("1.1") and not guard.allows("")


def test_a_package_that_is_not_installed_has_no_version():
    def missing(package):
        raise metadata.PackageNotFoundError(package)

    assert VersionGuard("mlx-lm", frozenset(), version=missing).installed() == ""
