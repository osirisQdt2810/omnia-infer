"""``VersionGuard``: only the listed vLLM versions (the manifest's ``tested_with``)."""

from __future__ import annotations

from importlib import metadata

from omnia_ext_vllm.patch.guard import VersionGuard
from omnia_ext_vllm.patch.tested import TESTED_WITH
from omnia_ext_vllm.system.checks import SystemChecks


def test_it_admits_listed_versions_only():
    guard = VersionGuard(frozenset({"0.16.0"}))

    assert guard.allows("0.16.0") and guard.allows("0.16.0+cu126")
    assert not guard.allows("0.17.0") and not guard.allows("")


def test_no_vllm_installed_is_no_version():
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    assert VersionGuard(frozenset({"0.16.0"}), version=missing).installed() == ""


def test_the_supported_versions_are_the_manifest_s():
    assert TESTED_WITH["vllm"] == SystemChecks.SUPPORTED
