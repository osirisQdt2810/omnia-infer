"""The pinned llama.cpp builds: one release, every platform the managed install supports."""

from __future__ import annotations

import re

import pytest

from omnia_infer.devices import Host
from omnia_infer.managed.pins import LlamaCppBuilds
from omnia_infer.managed.pins.builds import PINNED_BUILDS, TAG


@pytest.mark.parametrize("build", PINNED_BUILDS, ids=lambda b: f"{b.system}-{b.arch}-{b.backend}")
def test_every_build_is_pinned_by_size_and_digest_from_the_one_release(build):
    for asset in build.assets:
        assert asset.url.startswith(
            f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/")
        assert asset.size > 1_000_000 and re.fullmatch(r"[0-9a-f]{64}", asset.sha256)
    assert build.binary.endswith("llama-server.exe" if build.system == "windows"
                                 else "llama-server")


@pytest.mark.parametrize("system, arch, backends", [
    ("macos", "arm64", ["cpu", "metal"]),
    ("macos", "x86_64", ["cpu"]),
    ("windows", "x86_64", ["cpu", "vulkan", "cuda"]),
    ("linux", "x86_64", ["cpu", "cuda", "vulkan"]),
])
def test_each_supported_machine_has_its_builds(system, arch, backends):
    assert LlamaCppBuilds().backends(Host(system, arch)) == backends


def test_the_cuda_build_brings_its_runtime_and_says_what_driver_it_needs():
    builds = LlamaCppBuilds()
    cuda = builds.find(Host("windows", "x86_64"), "cuda")
    assert cuda.runtime and cuda.cuda == (12, 4)
    assert builds.cuda_needed("windows", "x86_64") == (12, 4)
    assert builds.cuda_needed("macos", "arm64") is None


def test_the_linux_cuda_runtime_is_on_the_servers_library_path():
    """It unpacks into a folder of its own, not beside llama-server."""
    cuda = LlamaCppBuilds().find(Host("linux", "x86_64"), "cuda")
    assert cuda.runtime and cuda.cuda == (12, 4)
    assert cuda.library_dirs == (cuda.runtime[0].name.removesuffix(".tar.gz"),)


def test_an_unpinned_machine_finds_nothing():
    assert LlamaCppBuilds().find(Host("linux", "riscv64"), "cpu") is None
