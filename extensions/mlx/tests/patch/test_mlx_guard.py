"""``VersionGuard``: the tested versions are the manifest's (``tested.py``); anything else, or a
package that is not installed, is refused."""

from __future__ import annotations

from importlib import metadata

from omnia_ext_mlx.patch.guard import VersionGuard
from omnia_ext_mlx.patch.tested import TESTED_WITH


def test_the_tested_versions_are_the_manifest_s():
    assert VersionGuard("mlx-lm").tested == TESTED_WITH["mlx-lm"]
    assert VersionGuard("mlx").tested == TESTED_WITH["mlx"]


def test_only_a_tested_version_is_allowed():
    guard = VersionGuard("mlx-lm", tested=frozenset({"1.0"}))

    assert guard.allows("1.0") and not guard.allows("1.1") and not guard.allows("")


def test_a_package_that_is_not_installed_has_no_version():
    def missing(package):
        raise metadata.PackageNotFoundError(package)

    assert VersionGuard("mlx-lm", version=missing).installed() == ""
