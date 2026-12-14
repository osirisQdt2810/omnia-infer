"""``SystemChecks``: Linux, a CUDA device and a tested vLLM pass; anything else says why."""

from __future__ import annotations

import pytest
from omnia_ext_vllm.patch.guard import VersionGuard
from omnia_ext_vllm.system.checks import SystemChecks

SUPPORTED = sorted(SystemChecks.SUPPORTED)[0]


def _guard(version):
    return VersionGuard(SystemChecks.SUPPORTED, version=lambda name: version)


def test_linux_cuda_on_a_supported_vllm_passes():
    assert SystemChecks(_guard(SUPPORTED), platform="linux", cuda=lambda: True).run() == ""


@pytest.mark.parametrize("platform, version, cuda, words", [
    ("darwin", SUPPORTED, True, "not Linux"),
    ("linux", "0.1.0", True, "vLLM 0.1.0 is not a version"),
    ("linux", SUPPORTED, False, "no CUDA device"),
])
def test_anything_else_says_why(platform, version, cuda, words):
    checks = SystemChecks(_guard(version), platform=platform, cuda=lambda: cuda)

    assert words in checks.run()
