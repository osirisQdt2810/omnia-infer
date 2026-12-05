"""Which llama-server a backend runs on: the operator's own, or the pinned build when this
machine's glibc can load it; decided from static checks, never by starting anything."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from omnia_infer.devices import CRuntime, Host, Reason
from omnia_infer.managed import (
    EngineUnusable,
    LlamaCppBuilds,
    LlamaServerCheck,
    LlamaServers,
)
from omnia_infer.managed.llama_server import shown
from tests.helpers import posix_only

JAMMY = CRuntime(glibc=(2, 35), glibcxx=(3, 4, 30))
NOBLE = CRuntime(glibc=(2, 39), glibcxx=(3, 4, 33))
UNKNOWN = CRuntime()
LOADER = (b"llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found "
          b"(required by libllama.so.1)\n")


class Runs:
    """Stands in for subprocess.run: answers ``output`` with ``code``, and counts the runs."""

    def __init__(self, output=b"version: 1.0.0-dev (build 1, commit 9183a55)\n", code=0):
        self.output, self.code, self.calls = output, code, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, self.code, self.output)


class Refuses:
    """A check that must not run anything: the capability decision is static."""

    def __call__(self, argv, **kw):
        raise AssertionError(f"ran {argv}")


def server(tmp_path, content=b"\x7fELF", name="llama-server"):
    path = tmp_path / name
    path.write_bytes(content)
    path.chmod(0o755)
    return path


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
        import omnia_infer.managed.llama_server as mod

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


def _servers(runtime=UNKNOWN, configured="", check=None, system="linux"):
    return LlamaServers(LlamaCppBuilds(), Host(system, "x86_64", runtime=runtime), configured,
                        check or LlamaServerCheck(Refuses()))


class TestChoosing:
    def test_the_pinned_build_where_this_glibc_loads_it(self):
        choice = _servers(NOBLE).choose("cuda")
        assert choice.usable and choice.fetches and choice.source == "pinned"
        assert choice.build.backend == "cuda"

    def test_an_older_glibc_has_no_server_and_says_what_to_do(self):
        choice = _servers(JAMMY).choose("cuda")
        assert not choice.usable and not choice.fetches
        assert choice.refusal.reason_code == Reason.GLIBC_TOO_OLD
        assert "glibc 2.35" in choice.refusal.reason and "--llamacpp-binary" in choice.refusal.reason
        assert choice.to_dict(installed=False) == {
            "installed": False, "source": "pinned", "backend": "cuda", "tag": "b12977",
            "reason_code": Reason.GLIBC_TOO_OLD, "reason": choice.refusal.reason}

    def test_the_cpu_build_still_loads_on_that_glibc(self):
        assert _servers(JAMMY).choose("cpu").usable

    def test_nothing_pinned_is_no_build(self):
        assert _servers(system="freebsd").choose("cpu").refusal.reason_code == Reason.NO_BUILD

    def test_the_operators_own_is_used_whatever_is_pinned(self, tmp_path):
        path = server(tmp_path, b"ggml_cuda_init")
        choice = _servers(JAMMY, configured=str(path)).choose("cuda")
        assert choice.usable and not choice.fetches and choice.build is None
        assert choice.to_dict(installed=True) == {"installed": True, "source": "local",
                                                  "path": shown(path), "backend": "cuda"}

    def test_the_operators_own_missing_is_reported_not_replaced(self, tmp_path):
        """No fallback to the prebuilt build: the operator chose this one."""
        choice = _servers(NOBLE, configured=str(tmp_path / "gone")).choose("cuda")
        assert not choice.usable and choice.source == "local" and choice.build is None
        assert choice.refusal.reason_code == Reason.ENGINE_UNUSABLE
        assert "does not exist" in choice.refusal.reason
        assert choice.to_dict(installed=True)["path"] == shown(tmp_path / "gone")

    def test_the_report_shows_the_users_home_as_a_tilde(self, tmp_path, monkeypatch):
        """Every token holder reads it, and the home folder names the server's account."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        path = server(tmp_path)
        out = _servers(configured=str(path)).choose("cuda").to_dict(installed=True)
        assert out["path"] == f"~{os.sep}llama-server"
        gone = _servers(configured=str(tmp_path / "gone")).choose("cuda").to_dict(True)
        assert gone["path"] == f"~{os.sep}gone" and str(tmp_path) not in gone["reason"]

    def test_choosing_never_runs_a_server(self, tmp_path):
        runs = Runs()
        path = server(tmp_path)
        _servers(JAMMY, configured=str(path), check=LlamaServerCheck(runs)).choose("cuda")
        assert runs.calls == []
