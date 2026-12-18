"""``scripts/ci/native`` (D39): every module is found by its ``ci.toml`` (a broken one fails
discovery), kept when it applies to the OS, and when the change reaches its folder or its
``paths`` (every module for a change to the driver, or an unknown change)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci.native.__main__ import NativeCli
from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.descriptor import Command, Descriptor, DescriptorError
from tests.scripts.ci.native.conftest import write

ROOT = Path(__file__).resolve().parents[4]


# ---- discovery -------------------------------------------------------------------------------

def test_discovery_finds_every_descriptor_where_modules_live(repo):
    catalog = ModuleCatalog.discover(repo)

    assert catalog.names() == ("extensions/kernels", "extensions/mlx", "native/go/worker",
                               "native/rust/kv-keys")
    rust = catalog.modules()[-1]
    assert rust.toolchain == "rust"
    assert rust.oses == ("ubuntu", "macos", "windows")
    assert [stage for stage, _ in rust.stages("ubuntu")] == ["format", "test", "check"]


def test_the_checkouts_own_descriptors_cover_the_old_jobs():
    catalog = ModuleCatalog.discover(ROOT)

    assert set(catalog.names()) == {"extensions/kernels", "extensions/mlx", "extensions/vllm",
                                    "native/go/gateway-worker", "native/rust/kv-keys"}
    assert {m.name: m.toolchain for m in catalog.modules()} == {
        "extensions/kernels": "python", "extensions/mlx": "python", "extensions/vllm": "python",
        "native/go/gateway-worker": "go", "native/rust/kv-keys": "rust"}
    assert [m.name for m in catalog.select("windows", None)] == [
        "native/go/gateway-worker", "native/rust/kv-keys"]


@pytest.mark.parametrize("text, error", [
    ('toolchain = "zig"\nos = ["ubuntu"]\n', "toolchain"),
    ('toolchain = "go"\nos = ["plan9"]\n', "os"),
    ('toolchain = "go"\nos = []\n', "os"),
    ('toolchain = "go"\nos = ["ubuntu"]\nextra = 1\n', "unknown keys"),
    ('toolchain = "go"\nos = ["ubuntu"]\nisolated = true\n', "isolated"),
    ('toolchain = "go"\nos = ["ubuntu"]\n[commands]\ndeploy = ["x"]\n', "stages"),
    ('toolchain = "go"\nos = ["ubuntu"]\n[commands]\ntest = [{ go = "x" }]\n', "command"),
    ('toolchain = "go"\nos = ["ubuntu"]\npaths = "src"\n', "paths"),
    ('toolchain = "go"\nos = [\n', "native/go/x/ci.toml"),
])
def test_a_broken_descriptor_fails_discovery_rather_than_dropping_its_module(tmp_path, text,
                                                                               error):
    write(tmp_path, "native/go/x", text)

    with pytest.raises(DescriptorError, match=error):
        ModuleCatalog.discover(tmp_path)


# ---- OS filtering ----------------------------------------------------------------------------

def test_select_keeps_the_modules_that_apply_to_the_os(repo):
    catalog = ModuleCatalog.discover(repo)

    assert [m.name for m in catalog.select("windows", None)] == ["native/rust/kv-keys"]
    assert [m.name for m in catalog.select("macos", None)] == [
        "extensions/kernels", "extensions/mlx", "native/rust/kv-keys"]
    assert catalog.skipped("windows", None)["extensions/kernels"] == "not on windows"


def test_a_command_limited_to_an_os_runs_only_there(repo):
    rust = ModuleCatalog.discover(repo).modules()[-1]

    assert dict(rust.stages("macos")).keys() == {"format", "test"}
    assert dict(rust.stages("ubuntu"))["check"] == (Command("linux only", ("ubuntu",)),)


# ---- impact filtering ------------------------------------------------------------------------

@pytest.mark.parametrize("changed, affected", [
    (["native/rust/kv-keys/src/lib.rs"], ["native/rust/kv-keys"]),
    (["src/omnia_infer/core/kv_keys/rust/binding.py"], ["native/rust/kv-keys"]),
    (["extensions/vllm/src/x.py"], ["extensions/kernels", "extensions/mlx"]),
    (["native/go/worker/ci.toml"], ["native/go/worker"]),
    (["README.md", "src/omnia_infer/cli.py"], []),
    (["src/omnia_infer/core/kv_keys_other.py"], []),
])
def test_affected_follows_each_modules_folder_and_paths(repo, changed, affected):
    assert list(ModuleCatalog.discover(repo).affected(changed)) == affected


@pytest.mark.parametrize("changed", [["scripts/ci/native/runner.py"], ["pyproject.toml"],
                                     [".github/workflows/pr-pipeline.yml"], None])
def test_a_change_to_the_driver_or_an_unknown_change_affects_every_module(repo, changed):
    catalog = ModuleCatalog.discover(repo)

    assert catalog.affected(changed) == catalog.names()


def test_select_runs_only_the_wanted_modules_and_says_why_the_rest_did_not(repo):
    catalog = ModuleCatalog.discover(repo)
    wanted = frozenset({"extensions/kernels", "native/go/worker", "gone/module"})

    assert [m.name for m in catalog.select("ubuntu", wanted)] == [
        "extensions/kernels", "native/go/worker"]
    assert catalog.skipped("ubuntu", wanted) == {"extensions/mlx": "not on ubuntu",
                                                 "native/rust/kv-keys": "not affected"}


@pytest.mark.parametrize("value, wanted", [
    ('["extensions/kernels"]', frozenset({"extensions/kernels"})), ("[]", frozenset()),
    ("", None),
    ("not json", None), ('{"a": 1}', None)])
def test_the_plans_module_list_reads_as_every_module_when_unreadable(value, wanted):
    assert NativeCli.wanted(value) == wanted


@pytest.mark.parametrize("pattern, path, matches", [
    ("src/**", "src/a/b.py", True), ("src/**", "srcs/a.py", False),
    ("tests/**/test_x.py", "tests/test_x.py", True),
    ("tests/**/test_x.py", "tests/a/test_x.py", True),
    ("tests/test_gateway_*", "tests/test_gateway_swap.py", True),
    ("tests/test_gateway_*", "tests/sub/test_gateway_swap.py", False),
    ("pyproject.toml", "extensions/kernels/pyproject.toml", False),
])
def test_globs(pattern, path, matches):
    assert bool(Descriptor.glob(pattern).fullmatch(path)) is matches
