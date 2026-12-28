"""This machine as a managed install names it."""

from __future__ import annotations

import pytest

import omnia_infer.core.devices.machine.host as mod
from omnia_infer.core.devices.machine.host import CRuntime, Host


@pytest.mark.parametrize("system, machine, expected", [
    ("Windows", "AMD64", ("windows", "x86_64")),
    ("Darwin", "arm64", ("macos", "arm64")),
    ("Darwin", "x86_64", ("macos", "x86_64")),
    ("Linux", "aarch64", ("linux", "arm64")),
    ("FreeBSD", "riscv64", ("freebsd", "riscv64")),
])
def test_one_name_per_os_and_architecture(monkeypatch, system, machine, expected):
    monkeypatch.setattr(mod.platform, "system", lambda: system)
    monkeypatch.setattr(mod.platform, "machine", lambda: machine)
    host = Host.current(cuda_needed=(12, 4))
    assert (host.system, host.arch, host.cuda_needed) == (*expected, (12, 4))


class TestTheCRuntime:
    """What a prebuilt Linux build needs of the machine, read without running anything."""

    def test_glibc_is_read_from_confstr(self, monkeypatch):
        monkeypatch.setattr(mod.os, "confstr", lambda name: "glibc 2.35", raising=False)
        assert CRuntime.read_glibc() == (2, 35)

    def test_without_confstr_it_asks_the_libc_version(self, monkeypatch):
        def missing(name):
            raise ValueError("unrecognized configuration name")

        monkeypatch.setattr(mod.os, "confstr", missing, raising=False)
        monkeypatch.setattr(mod.platform, "libc_ver", lambda: ("glibc", "2.39"))
        assert CRuntime.read_glibc() == (2, 39)

    def test_an_odd_confstr_answer_is_not_a_crash(self, monkeypatch):
        monkeypatch.setattr(mod.os, "confstr", lambda name: "glibc ", raising=False)
        monkeypatch.setattr(mod.platform, "libc_ver", lambda: ("", ""))
        assert CRuntime.read_glibc() is None

    def test_a_musl_or_other_libc_is_unknown(self, monkeypatch):
        monkeypatch.setattr(mod.os, "confstr", lambda name: None, raising=False)
        monkeypatch.setattr(mod.platform, "libc_ver", lambda: ("", ""))
        assert CRuntime.read_glibc() is None

    def test_glibcxx_is_the_newest_version_libstdcxx_provides(self, tmp_path):
        first, second = tmp_path / "a", tmp_path / "b"
        first.mkdir()
        second.mkdir()
        (second / "libstdc++.so.6").write_bytes(
            b"\x7fELF...GLIBCXX_3.4\x00GLIBCXX_3.4.9\x00GLIBCXX_3.4.30\x00GLIBCXX_3.4.29\x00"
            b"CXXABI_1.3.13\x00")
        assert CRuntime.read_glibcxx((str(first), str(second))) == (3, 4, 30)

    def test_no_libstdcxx_is_unknown(self, tmp_path):
        assert CRuntime.read_glibcxx((str(tmp_path),)) is None

    def test_only_linux_reads_it(self, monkeypatch):
        monkeypatch.setattr(mod.platform, "system", lambda: "Darwin")
        monkeypatch.setattr(mod, "_current_runtime", lambda: CRuntime((2, 35), (3, 4, 30)))
        assert Host.current().runtime == CRuntime()
        monkeypatch.setattr(mod.platform, "system", lambda: "Linux")
        assert Host.current().runtime == CRuntime((2, 35), (3, 4, 30))
