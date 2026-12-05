"""The operator's own llama-server: inspected from its file, and (``init``) its ``--version``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from omnia_infer.devices import Reason
from omnia_infer.managed import (
    EngineUnusable,
    LlamaServerCheck,
)
from tests.helpers import posix_only
from tests.managed.llama_server.fakes import LOADER, Refuses, Runs, server


class TestInspecting:
    def test_a_missing_server_is_unusable(self, tmp_path):
        with pytest.raises(EngineUnusable, match="does not exist") as refused:
            LlamaServerCheck(Refuses()).inspect(tmp_path / "llama-server")
        assert refused.value.reason_code == Reason.ENGINE_UNUSABLE

    @posix_only
    def test_a_server_that_is_not_executable_is_unusable(self, tmp_path):
        path = server(tmp_path)
        path.chmod(0o644)
        with pytest.raises(EngineUnusable, match="is not executable"):
            LlamaServerCheck(Refuses()).inspect(path)

    def test_cuda_linked_in_is_read_from_the_file_without_running_it(self, tmp_path):
        """A llama-server built with CUDA linked statically, as on the GPU server."""
        path = server(tmp_path, b"\x7fELF" + b"\0" * 100 + b"ggml_cuda_init\0")
        local = LlamaServerCheck(Refuses()).inspect(path)
        assert (local.path, local.backend, local.version) == (path, "cuda", "")

    def test_a_backend_library_beside_it_names_the_backend(self, tmp_path):
        path = server(tmp_path)
        (tmp_path / "libggml-vulkan.so").write_bytes(b"")
        assert LlamaServerCheck(Refuses()).inspect(path).backend == "vulkan"

    def test_a_marker_across_two_chunks_is_found(self, tmp_path, monkeypatch):
        import omnia_infer.managed.llama_server.llama_server_check as mod

        monkeypatch.setattr(mod, "_CHUNK", 16)
        path = server(tmp_path, b"x" * 10 + b"ggml_metal_init" + b"y" * 40)
        assert LlamaServerCheck(Refuses()).inspect(path).backend == "metal"

    def test_no_backend_is_the_cpu(self, tmp_path):
        assert LlamaServerCheck(Refuses()).inspect(server(tmp_path)).backend == "cpu"

    @posix_only
    def test_a_symlink_is_read_where_it_points(self, tmp_path):
        """bin/llama-server is often a link to the build folder, where the libraries are."""
        build = tmp_path / "build"
        build.mkdir()
        server(build)
        (build / "libggml-cuda.so").write_bytes(b"")
        (tmp_path / "llama-server").symlink_to(build / "llama-server")
        local = LlamaServerCheck(Refuses()).inspect(tmp_path / "llama-server")
        assert local.backend == "cuda" and local.path == tmp_path / "llama-server"


class TestVerifying:
    """``init --llamacpp-binary`` runs the operator's server once, as they set it."""

    def test_its_version_and_backend_are_read(self, tmp_path):
        runs = Runs(b"load_backend: loaded CUDA backend from libggml-cuda.so\n"
                    b"version: 1.0.0-dev (build 1, commit 9183a55)\n")
        local = LlamaServerCheck(runs).verify(server(tmp_path))
        assert (local.version, local.backend) == ("1.0.0-dev (build 1, commit 9183a55)", "cuda")
        assert runs.calls == [[str(tmp_path / "llama-server"), "--version"]]

    def test_a_loader_error_is_glibc_too_old_in_its_own_words(self, tmp_path):
        with pytest.raises(EngineUnusable) as refused:
            LlamaServerCheck(Runs(LOADER, code=1)).verify(server(tmp_path))
        assert refused.value.reason_code == Reason.GLIBC_TOO_OLD
        assert "exited with code 1" in str(refused.value)
        assert "version `GLIBC_2.38' not found" in str(refused.value)

    def test_any_other_failure_is_unusable(self, tmp_path):
        with pytest.raises(EngineUnusable, match="printed nothing") as refused:
            LlamaServerCheck(Runs(b"", code=127)).verify(server(tmp_path))
        assert refused.value.reason_code == Reason.ENGINE_UNUSABLE

    def test_a_server_that_does_not_answer_is_unusable(self, tmp_path):
        def hangs(argv, **kw):
            raise subprocess.TimeoutExpired(argv, kw["timeout"])

        with pytest.raises(EngineUnusable, match="did not answer --version within 30 s"):
            LlamaServerCheck(hangs).verify(server(tmp_path))

    def test_a_file_that_cannot_be_run_is_unusable(self, tmp_path):
        def wrong_format(argv, **kw):
            raise OSError(8, "Exec format error")

        with pytest.raises(EngineUnusable, match="could not be run: Exec format error"):
            LlamaServerCheck(wrong_format).verify(server(tmp_path))

    @posix_only
    def test_a_real_binary_that_fails_to_load_says_why(self, tmp_path):
        """A stand-in llama-server that fails as the loader does on an older glibc."""
        path = tmp_path / "llama-server"
        path.write_text(f"#!{sys.executable}\nimport sys\n"
                        f"sys.stderr.write({LOADER.decode()!r})\nsys.exit(1)\n")
        path.chmod(0o755)
        with pytest.raises(EngineUnusable) as refused:
            LlamaServerCheck().verify(path)
        assert refused.value.reason_code == Reason.GLIBC_TOO_OLD
        assert "GLIBC_2.38' not found" in str(refused.value)

    def test_the_home_folder_is_not_shown(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        with pytest.raises(EngineUnusable) as refused:
            LlamaServerCheck(Refuses()).verify(tmp_path / "missing")
        assert str(refused.value) == f"~{os.sep}missing does not exist"
