"""``PythonProvisioner``: a host interpreter in range, else whichever PINNED standalone build
satisfies the requirement — never one pin handed over unconditionally (0.6.1's bug: the only
pin was 3.12.16, so a 3.13-only engine's env was built from a mismatched interpreter, and pip
failed with an opaque exit code instead of ``NoPythonAvailable`` saying why)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import PythonRequirement
from omnia_infer.library.install.env.python_builds import ARCHIVE_ROOT, StandalonePythonPins
from omnia_infer.library.install.env.python_provisioner import (
    NoPythonAvailable,
    PythonProvisioner,
)


class _Done:
    """Stands in for ``subprocess.run``'s own result: a host candidate's reported version."""

    def __init__(self, returncode, stdout):
        self.returncode = returncode
        self.stdout = stdout


class FakeFetch:
    def __init__(self):
        self.fetched = []

    def fetch(self, asset, dest, progress):
        self.fetched.append(asset)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not a real archive, unpacked by FakeArchive below")


class PoisonFetch:
    """Raises the moment it is touched: proves ``provision()`` never reaches a fetcher when it
    has already decided nothing can satisfy the requirement — never a real network call."""

    def fetch(self, *args, **kwargs):
        raise AssertionError("provision() must not fetch anything here")


def _fake_archive(monkeypatch):
    """``Archive(path).unpack(dest)`` drops the binary ``provision()`` looks for, at the path a
    real python-build-standalone archive unpacks to — no real tar/gzip involved."""

    class FakeArchive:
        def __init__(self, path):
            self.path = path

        def unpack(self, dest):
            for suffix in ("bin/python3", "python.exe"):  # posix and windows alike
                binary = dest / ARCHIVE_ROOT / suffix
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_text("fake")

    monkeypatch.setattr("omnia_infer.library.install.env.python_provisioner.Archive", FakeArchive)


def _env(os_name="linux", arch="x86_64") -> Environment:
    return Environment(Platform(os_name, arch, "cpu"), MemoryModel("discrete", 16384))


def test_a_host_interpreter_in_range_wins_over_any_pin(tmp_path):
    provisioner = PythonProvisioner(
        which=lambda name: "/usr/bin/python3.12" if name == "python3.12" else None,
        run=lambda *a, **k: _Done(0, "3 12"))
    binary = provisioner.provision(PythonRequirement((3, 12), (3, 13)), _env(), tmp_path)
    assert binary == Path("/usr/bin/python3.12")


def test_with_no_host_match_the_pin_that_satisfies_the_requirement_is_fetched(tmp_path,
                                                                              monkeypatch):
    _fake_archive(monkeypatch)
    fetch = FakeFetch()
    provisioner = PythonProvisioner(fetch=fetch, which=lambda name: None)

    binary = provisioner.provision(PythonRequirement((3, 13), (3, 14)), _env(), tmp_path)

    assert fetch.fetched[0] == StandalonePythonPins().archive_for((3, 13), "linux", "x86_64")
    assert "3.13.18" in str(binary)
    assert binary.is_file()


def test_two_different_requirements_with_no_host_match_get_two_different_pins(tmp_path,
                                                                              monkeypatch):
    """The exact review complaint: one pin cannot serve both a 3.12 lock (vllm) and a 3.13 one
    (diffusers/faster_whisper/piper/sentence_onnx/mlx) — each must get its OWN provisioned
    interpreter."""
    _fake_archive(monkeypatch)
    fetch = FakeFetch()
    provisioner = PythonProvisioner(fetch=fetch, which=lambda name: None)

    vllm_python = provisioner.provision(PythonRequirement((3, 12), (3, 13)), _env(), tmp_path)
    diffusers_python = provisioner.provision(PythonRequirement((3, 13), (3, 14)), _env(),
                                             tmp_path)

    assert "3.12.16" in str(vllm_python)
    assert "3.13.18" in str(diffusers_python)
    assert vllm_python != diffusers_python


def test_no_pin_satisfies_the_requirement_raises_with_a_clear_message(tmp_path):
    provisioner = PythonProvisioner(fetch=PoisonFetch(), which=lambda name: None)

    with pytest.raises(NoPythonAvailable, match="3.9"):
        provisioner.provision(PythonRequirement((3, 9), (3, 10)), _env(), tmp_path)


def test_an_unprovisioned_platform_raises_with_a_clear_message(tmp_path):
    provisioner = PythonProvisioner(fetch=PoisonFetch(), which=lambda name: None)

    with pytest.raises(NoPythonAvailable, match="freebsd"):
        provisioner.provision(PythonRequirement((3, 12), (3, 13)), _env("freebsd", "x86_64"),
                              tmp_path)
