"""The pinned CUDA libraries speech recognition loads on NVIDIA."""

from __future__ import annotations

import re

import pytest

from omnia_infer.devices import Host
from omnia_infer.managed.pins import CudaLibsPins
from omnia_infer.managed.pins.gpu_libs import PINNED_CUDA_LIBS


@pytest.mark.parametrize("libs", PINNED_CUDA_LIBS, ids=lambda libs: libs.system)
def test_each_is_nvidias_own_wheel_pinned_by_size_and_digest(libs):
    for wheel in libs.wheels:
        assert re.fullmatch(r"https://files\.pythonhosted\.org/packages/.+/"
                            r"nvidia_cublas_cu12-12\.8\.4\.1-py3-none-\w+\.whl", wheel.url)
        assert wheel.size > 100_000_000 and re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)
    assert libs.tag == "cublas-12.8.4.1"


def test_the_cuda_machines_have_them_and_no_other():
    pins = CudaLibsPins()
    assert pins.find(Host("linux", "x86_64")).system == "linux"
    assert pins.find(Host("windows", "x86_64")).system == "windows"
    assert pins.find(Host("macos", "arm64")) is None
