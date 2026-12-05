"""A pinned build or model, into a managed home: whole, executable, and fetched once."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import zipfile

import httpx
import pytest

from omnia_infer.devices import Host
from omnia_infer.managed import (
    FetchError,
    Installer,
    LlamaCppBuild,
    LlamaCppBuilds,
    ManagedHome,
    ModelCatalog,
    ModelPin,
    PinnedAsset,
    PinnedFetch,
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
    model = _asset("m.gguf", MODEL)
    catalog = ModelCatalog([ModelPin("m", "r/r", "0" * 40, "m.gguf", model.size, model.sha256,
                                     "MIT", 100)], {"cpu": ("m",)})
    home = ManagedHome(tmp_path / "home")
    # The model's URL is Hugging Face's shape: serve it under that name too.
    server.files[catalog.get("m").asset.url] = MODEL
    installer = Installer(home, fetch=server.fetch(), host=HOST, builds=builds, catalog=catalog)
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

    def test_a_backend_with_no_pinned_build_is_refused(self, setup):
        installer, _, _ = setup
        with pytest.raises(FetchError, match="no llama.cpp vulkan build is pinned for linux"):
            installer.engine("vulkan", _quiet)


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
