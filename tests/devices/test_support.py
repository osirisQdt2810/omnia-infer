"""This machine as a managed install names it, and a probe's answer."""

from __future__ import annotations

import pytest

import omnia_llm.devices.support as mod
from omnia_llm.devices import Host, Reason, Support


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


def test_nothing_found_is_no_gpu_with_a_reason():
    answer = Support.absent()
    assert (answer.found, answer.supported, answer.reason_code) == (False, False, Reason.NO_GPU)
    assert answer.to_dict() == {"supported": False, "backend": "",
                                "reason_code": "no_gpu", "reason": answer.reason}
