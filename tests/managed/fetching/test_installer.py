"""A pinned build or model, into a managed home: whole, executable, and fetched once."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import tarfile
import zipfile

import httpx
import pytest

from omnia_infer.devices import CRuntime, Host, Reason
from omnia_infer.managed import (
    CudaLibs,
    CudaLibsPins,
    DiskFull,
    DiskSpace,
    EngineUnusable,
    FetchError,
    Installer,
    LlamaCppBuild,
    LlamaCppBuilds,
    ManagedHome,
    ModeFit,
    ModelCatalog,
    ModelPin,
    PinnedAsset,
    PinnedFetch,
    UnsafeArchive,
)

HOST = Host("linux", "x86_64")


def _tar_gz(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644  # not executable as packed
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def _asset(name, body):
    return PinnedAsset(f"https://example.invalid/{name}", len(body),
                       hashlib.sha256(body).hexdigest())


class Server:
    """Serves fixed bodies by URL, and counts the requests."""

    def __init__(self, files):
        self.files = {f"https://example.invalid/{name}": body for name, body in files.items()}
        self.asked: list[str] = []

    def fetch(self):
        def respond(request):
            self.asked.append(str(request.url))
            return httpx.Response(200, content=self.files[str(request.url)])

        return PinnedFetch(httpx.Client(transport=httpx.MockTransport(respond)))


def _quiet(name):
    return lambda done, total: None


ARCHIVE = _tar_gz({"llama-x/llama-server": b"#!/bin/sh\n", "llama-x/libllama.so": b"lib"})
#: A Windows build: the server at the archive's root, its CUDA runtime in a second archive.
WINDOWS_ARCHIVE = _zip({"llama-server.exe": b"MZ", "ggml-cuda.dll": b"dll"})
RUNTIME = _zip({"cudart64_12.dll": b"dll"})
MODEL = b"gguf-model"
#: A speech model: a folder of several files.
SPEECH_FILES = {"config.json": b"{}", "model.bin": b"weights", "tokenizer.json": b"[]"}
FIT = {"cpu": ModeFit(100), "gpu": ModeFit(100)}
#: NVIDIA's cuBLAS wheel, in miniature: its libraries, and what is not kept.
WHEEL = _zip({"nvidia/cublas/lib/libcublas.so.12": b"so", "nvidia/cublas/lib/libcublasLt.so.12":
              b"so", "nvidia/cublas/bin/cublas64_12.dll": b"dll",
              "nvidia/cublas/include/cublas.h": b"h", "nvidia/__init__.py": b"",
              "nvidia_cublas_cu12-12.8.4.1.dist-info/RECORD": b"r",
              "nvidia/cublas/lib/../../../escape.so": b"x"})


@pytest.fixture
def setup(tmp_path):
    server = Server({"llama.tar.gz": ARCHIVE, "llama-cuda.zip": WINDOWS_ARCHIVE,
                     "cudart.zip": RUNTIME, "m.gguf": MODEL})
    builds = LlamaCppBuilds([
        LlamaCppBuild("linux", "x86_64", "cpu", _asset("llama.tar.gz", ARCHIVE),
                      "llama-x/llama-server"),
        LlamaCppBuild("linux", "x86_64", "cuda", _asset("llama-cuda.zip", WINDOWS_ARCHIVE),
                      "llama-server.exe", runtime=(_asset("cudart.zip", RUNTIME),),
                      cuda=(12, 4)),
    ])
    for name, body in SPEECH_FILES.items():
        server.files[f"https://example.invalid/w/{name}"] = body
    catalog = ModelCatalog([
        ModelPin("m", "text", "llamacpp", "MIT", (_asset("m.gguf", MODEL),), FIT),
        ModelPin("w", "stt", "faster_whisper", "MIT", tuple(
            PinnedAsset(f"https://example.invalid/w/{name}", len(body),
                        hashlib.sha256(body).hexdigest(), name)
            for name, body in SPEECH_FILES.items()), FIT),
    ], {})
    home = ManagedHome(tmp_path / "home")
    server.files["https://example.invalid/cublas.whl"] = WHEEL
    cuda = CudaLibsPins([CudaLibs("linux", "x86_64", (_asset("cublas.whl", WHEEL),),
                                  tag="cublas-test")])
    installer = Installer(home, fetch=server.fetch(), host=HOST, builds=builds, catalog=catalog,
                          disk=DiskSpace(lambda path: 10**12), cuda_libs=cuda)
    return installer, server, home


class TestTheEngine:
    def test_the_build_is_unpacked_whole_and_executable(self, setup):
        installer, _, home = setup
        binary = installer.engine("cpu", _quiet)
        assert binary == home.root / "bin" / "llama.cpp" / "b12977-cpu" / "llama-x" / "llama-server"
        assert (binary.parent / "libllama.so").is_file()
        if os.name != "nt":
            assert os.access(binary, os.X_OK)

    def test_the_archive_is_not_kept_once_unpacked(self, setup):
        installer, _, home = setup
        installer.engine("cpu", _quiet)
        assert list((home.root / "bin" / ".downloads").iterdir()) == []

    def test_the_cuda_runtime_lands_beside_the_server(self, setup):
        installer, _, _ = setup
        binary = installer.engine("cuda", _quiet)
        assert binary.name == "llama-server.exe"
        assert (binary.parent / "cudart64_12.dll").is_file()

    def test_a_build_that_is_here_is_not_fetched_again(self, setup):
        installer, server, _ = setup
        installer.engine("cpu", _quiet)
        server.asked.clear()
        installer.engine("cpu", _quiet)
        assert server.asked == []

    def test_a_failed_fetch_leaves_no_build_folder(self, setup):
        installer, server, home = setup
        server.files["https://example.invalid/cudart.zip"] = b"tampered"
        with pytest.raises(FetchError):
            installer.engine("cuda", _quiet)
        assert not (home.root / "bin" / "llama.cpp" / "b12977-cuda").exists()
        assert not (home.root / "bin" / "llama.cpp" / "b12977-cuda.partial").exists()

    def test_an_archive_that_will_not_unpack_is_not_left_behind(self, setup):
        installer, server, home = setup
        bad = _tar_gz({"../escape": b"x"})
        server.files["https://example.invalid/llama.tar.gz"] = bad
        installer.builds = LlamaCppBuilds([LlamaCppBuild(
            "linux", "x86_64", "cpu", _asset("llama.tar.gz", bad), "llama-x/llama-server")])
        with pytest.raises(UnsafeArchive):
            installer.engine("cpu", _quiet)
        assert list((home.root / "bin" / ".downloads").iterdir()) == []

    def test_a_backend_with_no_pinned_build_is_refused(self, setup):
        installer, _, _ = setup
        with pytest.raises(FetchError, match="no llama.cpp vulkan build is pinned for linux"):
            installer.engine("vulkan", _quiet)

    def test_a_glibc_older_than_the_build_needs_downloads_nothing(self, setup):
        """Ubuntu 22.04 and a build from 24.04: refused from the versions, before a byte."""
        installer, server, home = setup
        installer.host = Host("linux", "x86_64", runtime=CRuntime((2, 35), (3, 4, 30)))
        installer.builds = LlamaCppBuilds([dataclasses.replace(
            installer.builds.find(HOST, "cpu"), glibc=(2, 38), glibcxx=(3, 4, 32))])
        with pytest.raises(EngineUnusable, match="This Linux has glibc 2.35") as refused:
            installer.engine("cpu", _quiet)
        assert refused.value.reason_code == Reason.GLIBC_TOO_OLD
        assert server.asked == [] and not (home.root / "bin").exists()

    def test_a_glibc_new_enough_fetches_as_before(self, setup):
        installer, _, _ = setup
        installer.host = Host("linux", "x86_64", runtime=CRuntime((2, 39), (3, 4, 33)))
        installer.builds = LlamaCppBuilds([dataclasses.replace(
            installer.builds.find(HOST, "cpu"), glibc=(2, 38), glibcxx=(3, 4, 32))])
        assert installer.engine("cpu", _quiet).is_file()


class TestTheModel:
    def test_the_model_lands_in_the_homes_cache(self, setup):
        installer, _, home = setup
        path = installer.model("m", _quiet)
        assert path == home.root / ".model-cache" / "gguf" / "m.gguf"
        assert path.read_bytes() == MODEL

    def test_an_unknown_model_is_refused(self, setup):
        installer, _, _ = setup
        with pytest.raises(KeyError, match="known: m"):
            installer.model("nope", _quiet)


class TestTheSpeechModel:
    def test_its_files_land_in_one_folder_whole(self, setup):
        installer, _, home = setup
        folder = installer.model("w", _quiet)
        assert folder == home.root / ".model-cache" / "whisper" / "w"
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == SPEECH_FILES
        assert not folder.with_name("w.partial").exists()
        assert home.has_model(installer.catalog.get("w"))

    def test_a_failed_file_leaves_no_folder(self, setup):
        installer, server, home = setup
        server.files["https://example.invalid/w/tokenizer.json"] = b"tampered"
        with pytest.raises(FetchError, match="tokenizer.json"):
            installer.model("w", _quiet)
        assert not (home.root / ".model-cache" / "whisper" / "w").exists()
        assert not (home.root / ".model-cache" / "whisper" / "w.partial").exists()

    def test_a_cancel_from_the_progress_callback_leaves_nothing(self, setup):
        installer, _, home = setup

        class Cancelled(Exception):
            pass

        def progress(name):
            def tick(done, total):
                if name == "model.bin":
                    raise Cancelled()
            return tick

        with pytest.raises(Cancelled):
            installer.model("w", progress)
        whisper = home.root / ".model-cache" / "whisper"
        assert not whisper.exists() or not any(whisper.rglob("*"))

    def test_a_model_that_is_here_is_not_fetched_again(self, setup):
        installer, server, _ = setup
        installer.model("w", _quiet)
        server.asked.clear()
        installer.model("w", _quiet)
        assert server.asked == []


class TestTheDisk:
    def test_a_fetch_with_no_room_downloads_nothing_and_says_how_much(self, setup):
        installer, server, _ = setup
        installer.disk = DiskSpace(lambda path: 5)
        with pytest.raises(DiskFull, match="not enough disk space: need .*, have 0 MB"):
            installer.model("m", _quiet)
        with pytest.raises(DiskFull):
            installer.engine("cpu", _quiet)
        assert server.asked == []

    def test_only_what_is_missing_counts(self, setup):
        installer, _, home = setup
        assert installer.model_bytes("w") == sum(len(b) for b in SPEECH_FILES.values())
        installer.model("w", _quiet)
        assert installer.model_bytes("w") == 0
        # A folder missing one file is fetched whole again: all of it counts.
        (home.model_path(installer.catalog.get("w")) / "tokenizer.json").unlink()
        assert installer.model_bytes("w") == sum(len(b) for b in SPEECH_FILES.values())
        assert installer.engine_bytes("cpu") == len(ARCHIVE) * 3
        installer.engine("cpu", _quiet)
        assert installer.engine_bytes("cpu") == 0

    def test_sizes_read_as_a_person_reads_them(self):
        assert DiskSpace.human(2_600_000_000) == "2.6 GB"
        assert DiskSpace.human(640_000_000) == "640 MB"

    def test_the_free_space_is_asked_where_the_home_will_be(self, tmp_path):
        asked = []
        DiskSpace(lambda path: asked.append(path) or 10**12).require(tmp_path / "a" / "b", 1)
        assert asked == [tmp_path]


class TestTheCudaLibraries:
    def test_only_the_libraries_are_kept_flat_in_one_folder(self, setup):
        installer, _, home = setup
        folder = installer.gpu_libs(_quiet)
        assert folder == home.root / "bin" / "cuda-libs" / "cublas-test"
        assert sorted(p.name for p in folder.iterdir()) == [
            "cublas64_12.dll", "libcublas.so.12", "libcublasLt.so.12"]
        assert not (home.root / "bin" / ".downloads" / "cublas.whl").exists()
        assert not (home.root / "escape.so").exists()

    def test_they_are_fetched_once(self, setup):
        installer, server, _ = setup
        installer.gpu_libs(_quiet)
        server.asked.clear()
        installer.gpu_libs(_quiet)
        assert server.asked == [] and installer.gpu_libs_bytes() == 0

    def test_a_host_with_none_pinned_is_refused(self, setup):
        installer, _, _ = setup
        installer.host = Host("macos", "arm64")
        with pytest.raises(FetchError, match="no CUDA libraries are pinned for macos"):
            installer.gpu_libs(_quiet)


def test_a_cuda_libs_member_is_kept_only_from_a_library_folder():
    assert CudaLibs.wanted("nvidia/cublas/lib/libcublasLt.so.12")
    assert CudaLibs.wanted("nvidia/cublas/bin/cublasLt64_12.dll")
    assert not CudaLibs.wanted("nvidia/cublas/include/cublas_api.h")
    assert not CudaLibs.wanted("nvidia/cublas/lib/../../../x.so")
    assert not CudaLibs.wanted("libcublas.so.12")
