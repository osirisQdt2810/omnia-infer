"""Which llama-server a backend runs on: the operator's own, or the pinned build when this
machine's glibc can load it; decided from static checks, never by starting anything."""

from __future__ import annotations

import os

from omnia_infer.devices import Host, Reason
from omnia_infer.managed import LlamaCppBuilds, LlamaServerCheck, LlamaServers
from omnia_infer.managed.llama_server import shown
from tests.managed.llama_server.fakes import JAMMY, NOBLE, UNKNOWN, Refuses, Runs, server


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
