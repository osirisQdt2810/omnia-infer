"""``scripts/ci/native`` (D39): the ``Native (<os>)`` job runs every selected module, each in
its log group, stops a module at its first failing command, fails the job only after every
module has run, and writes the per-module summary and the step outputs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

from scripts.ci.native.__main__ import NativeCli
from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.check.runner import ModuleRunner, Outcome
from scripts.ci.native.check.summary import RunSummary
from scripts.ci.native.outputs import GithubOutput
from tests.scripts.ci.native.conftest import FakeRunner

# ---- running and failure aggregation ---------------------------------------------------------

def test_run_runs_every_module_then_fails_for_any_failure(repo, monkeypatch, tmp_path, capsys):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    runner = FakeRunner(failing={"extensions/kernels"})
    cli = NativeCli(root=repo, runner=runner)

    code = cli.main(["run", "--os", "macos", "--modules", ""])

    assert code == 1
    assert runner.ran == ["extensions/kernels", "extensions/mlx", "native/rust/kv-keys"]
    table = summary_file.read_text()
    assert "| `extensions/kernels` | **FAIL** at test: `boom` |" in table
    assert "| `native/go/worker` | skipped (not on macos) | |" in table
    assert "extensions/kernels: FAILED at test" in capsys.readouterr().out


def test_run_passes_when_every_selected_module_passes(repo, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    runner = FakeRunner(failing={"native/rust/kv-keys"})

    code = NativeCli(root=repo, runner=runner).main(
        ["run", "--os", "ubuntu", "--modules", json.dumps(["extensions/kernels"])])

    assert (code, runner.ran) == (0, ["extensions/kernels"])


def test_the_module_runner_stops_a_module_at_its_first_failing_command(repo, tmp_path, capsys):
    ran = []

    def executor(script, cwd, env):
        ran.append(script)
        return 3 if script == "cargo test" else 0

    rust = ModuleCatalog.discover(repo).modules()[-1]
    outcome = ModuleRunner(repo, "ubuntu", executor, scratch=tmp_path).run(rust)

    assert ran == ["cargo fmt --check", "cargo test"]
    assert (outcome.passed, outcome.failed_stage, outcome.failed_command) == (
        False, "test", "cargo test")
    out = capsys.readouterr().out
    assert out.startswith("::group::native/rust/kv-keys\n")
    assert "::endgroup::\n::error title=native/rust/kv-keys::test failed: cargo test" in out


def test_commands_see_the_repository_the_module_and_a_scratch_folder(repo, tmp_path):
    seen = {}

    def executor(script, cwd, env):
        seen.update(cwd=cwd, **{k: env[k] for k in ("REPO", "MODULE", "OMNIA_CI_OUT", "EXE")})
        return 0

    go = ModuleCatalog.discover(repo).modules()[2]
    ModuleRunner(repo, "windows", executor, scratch=tmp_path).run(go)

    assert seen["cwd"] == go.folder
    assert seen["REPO"] == repo.resolve().as_posix()
    assert seen["MODULE"] == (repo / "native/go/worker").resolve().as_posix()
    assert seen["OMNIA_CI_OUT"] == (tmp_path / "native-go-worker").as_posix()
    assert seen["EXE"] == ".exe"


def test_an_isolated_module_runs_in_a_venv_of_its_own(repo, tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(ModuleRunner, "_make_venv", staticmethod(made.append))
    kernels = ModuleCatalog.discover(repo).modules()[0]

    env = ModuleRunner(repo, "ubuntu", scratch=tmp_path).environment(kernels)

    venv = tmp_path / "extensions-kernels" / "venv"
    assert made == [venv]
    assert env["VIRTUAL_ENV"] == str(venv)
    assert env["PATH"].startswith(str(venv / ("Scripts" if sys.platform == "win32" else "bin")))


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None,
                    reason="bash as a workflow runs it")
def test_bash_runs_with_errexit_and_pipefail(tmp_path):
    run = ModuleRunner._bash

    assert run("true", tmp_path, {"PATH": "/usr/bin:/bin"}) == 0
    assert run("false | true", tmp_path, {"PATH": "/usr/bin:/bin"}) == 1
    assert run("false\ntrue", tmp_path, {"PATH": "/usr/bin:/bin"}) == 1


def test_summary_escapes_a_failed_commands_pipes():
    summary = RunSummary("ubuntu", [Outcome("m", False, 1.0, "format", "a || b\nnext")], {})

    assert "**FAIL** at format: `a \\|\\| b`" in summary.markdown()
    assert not summary.passed


# ---- the Test plan and the toolchains --------------------------------------------------------

def test_affected_writes_the_plans_output(repo, monkeypatch, tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit",
                    "-qm", "base"], cwd=repo, check=True)
    (repo / "native/go/worker/main.go").write_text("package main\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    assert NativeCli(root=repo).main(["affected", "--changed-from", "HEAD"]) == 0
    assert NativeCli(root=repo).main(["affected", "--changed-from", "no-such-ref"]) == 0

    first, second = output.read_text().splitlines()
    assert first == 'native-modules=["native/go/worker"]'
    assert json.loads(second.partition("=")[2]) == list(ModuleCatalog.discover(repo).names())


def test_toolchains_names_only_what_the_selected_modules_need(repo, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    NativeCli(root=repo).main(["toolchains", "--os", "macos", "--modules",
                               '["extensions/kernels"]'])
    NativeCli(root=repo).main(["toolchains", "--os", "ubuntu", "--modules", ""])
    NativeCli(root=repo).main(["toolchains", "--os", "windows", "--modules", "[]"])

    assert output.read_text() == (
        "any=true\nrust=false\ngo=false\nrust-workspaces=\n"
        "any=true\nrust=true\ngo=true\nrust-workspaces=native/rust/kv-keys\n"
        "any=false\nrust=false\ngo=false\nrust-workspaces=\n")


def test_a_multi_line_output_gets_a_delimiter(monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    GithubOutput.write({"rust-workspaces": "a\nb"})

    key, *values = output.read_text().splitlines()
    assert key.startswith("rust-workspaces<<EOF_")
    assert values == ["a", "b", key.partition("<<")[2]]
