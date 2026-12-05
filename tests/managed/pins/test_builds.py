"""The pinned llama.cpp builds: one release, every platform the managed install supports."""

from __future__ import annotations

import re

import pytest

from omnia_infer.devices import CRuntime, Host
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


#: Ubuntu 22.04's runtime, as on the GPU server the CUDA build was found failing on.
JAMMY = CRuntime(glibc=(2, 35), glibcxx=(3, 4, 30))
UNKNOWN = CRuntime()


def _linux(runtime=UNKNOWN):
    return Host("linux", "x86_64", runtime=runtime)


def test_every_linux_build_says_what_glibc_and_libstdcxx_it_needs():
    for build in PINNED_BUILDS:
        if build.system == "linux":
            assert build.glibc and build.glibcxx, build.backend
        else:
            assert build.glibc is None and build.glibcxx is None


def test_the_linux_cuda_build_needs_ubuntu_24_04s_runtime():
    """What its libraries ask the loader for: GLIBC_2.38 and GLIBCXX_3.4.32."""
    cuda = LlamaCppBuilds().find(_linux(), "cuda")
    assert (cuda.glibc, cuda.glibcxx) == ((2, 38), (3, 4, 32))


def test_an_older_glibc_says_both_versions_and_what_to_do():
    cuda = LlamaCppBuilds().find(_linux(JAMMY), "cuda")
    why = cuda.runtime_shortfall(_linux(JAMMY))
    assert "This Linux has glibc 2.35 and GLIBCXX 3.4.30" in why
    assert "needs glibc 2.38 and GLIBCXX 3.4.32" in why
    assert "--llamacpp-binary" in why and "newer distribution" in why


def test_only_what_is_short_is_named():
    cuda = LlamaCppBuilds().find(_linux(), "cuda")
    why = cuda.runtime_shortfall(_linux(CRuntime((2, 39), (3, 4, 30))))
    assert "GLIBCXX 3.4.30" in why and "glibc" not in why.split(";")[0]


@pytest.mark.parametrize("backend", ["cpu", "vulkan"])
def test_the_other_linux_builds_load_on_ubuntu_22_04(backend):
    build = LlamaCppBuilds().find(_linux(JAMMY), backend)
    assert build.runtime_shortfall(_linux(JAMMY)) == ""


def test_an_unknown_runtime_is_no_reason_to_refuse():
    cuda = LlamaCppBuilds().find(_linux(), "cuda")
    assert cuda.runtime_shortfall(_linux(CRuntime())) == ""
    assert cuda.runtime_shortfall(_linux(CRuntime(glibc=(2, 39)))) == ""
