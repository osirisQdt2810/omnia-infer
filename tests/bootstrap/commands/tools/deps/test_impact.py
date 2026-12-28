"""``ImpactGraph``: an entry's closure through ``used_by`` (an engine implies its module, that
module's mirrored tests and the catalog models naming it; a model the catalog's tests; an entry
the generated module it is rendered into), and the diff between two manifests (D39)."""

from __future__ import annotations

import pytest

from omnia_infer.bootstrap.commands.tools.deps.impact import Codebase, Impact, ImpactGraph
from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest
from tests.bootstrap.commands.tools.deps.conftest import ENGINES, MODELS, manifest_text


def test_an_engine_implies_its_module_its_tests_and_its_models(manifest, codebase):
    impact = ImpactGraph(manifest, codebase).of("llamacpp-macos-arm64")

    assert impact.entries == ("binary:llamacpp-macos-arm64",)
    assert impact.engines == ("llamacpp",)
    assert impact.models == ("qwen3-4b",)
    assert impact.modules == ("omnia_infer.engines.text.backends.llamacpp.engine",
                              "omnia_infer.engines.text.backends.llamacpp.pins")
    assert impact.tests == ("tests/engines/text/backends/llamacpp/test_engine.py",
                            "tests/engines/text/backends/llamacpp/test_engine_args.py",
                            "tests/library/catalog")
    assert impact.full_suite is False


def test_a_lock_implies_its_engine(manifest, codebase):
    impact = ImpactGraph(manifest, codebase).of("mlx-lm")

    assert impact.engines == ("mlx",)
    assert impact.tests == ("tests/engines/text/backends/mlx/test_engine.py",)
    assert impact.models == ()


def test_module_test_and_ci_references_are_followed(manifest, codebase):
    graph = ImpactGraph(manifest, codebase)

    assert graph.of("cpython-3.13-aarch64-apple-darwin").tests == (
        "tests/library/install/env/test_python_builds.py",)
    assert "tests/library/catalog/test_catalog_golden.py" in graph.of(
        "cublas-linux-x86_64").tests
    assert graph.of("uv").ci_jobs == ("locks",)


def test_the_tests_of_a_module_that_imports_an_implied_one_are_followed(repo, manifest):
    consumer = repo / "src/omnia_infer/library/install/env/python_provisioner.py"
    consumer.write_text("from omnia_infer.library.install.env import (\n"
                        "    other,\n    python_builds,\n)\n")
    (repo / "tests/library/install/env/test_python_provisioner.py").write_text("")
    bystander = repo / "src/omnia_infer/library/install/env/bystander.py"
    bystander.write_text("import omnia_infer.library.install.env.python_builds_extra\n")
    (repo / "tests/library/install/env/test_bystander.py").write_text("")
    codebase = Codebase(repo, ENGINES, MODELS)

    assert codebase.importers_of("omnia_infer.library.install.env.python_builds") == (
        "omnia_infer.library.install.env.python_provisioner",)
    assert ImpactGraph(manifest, codebase).of("cpython-3.13-aarch64-apple-darwin").tests == (
        "tests/library/install/env/test_python_builds.py",
        "tests/library/install/env/test_python_provisioner.py")


def test_one_name_may_stand_for_several_entries(manifest, codebase):
    impact = ImpactGraph(manifest, codebase).of("kokoro-82m")

    assert impact.entries == ("weights:kokoro-82m/model", "weights:kokoro-82m/voices")
    assert impact.models == ("kokoro-82m",)
    assert "omnia_infer.engines.tts.backends.kokoro.worker.pins" in impact.modules


def test_an_unknown_name_is_a_key_error(manifest, codebase):
    with pytest.raises(KeyError, match="no manifest entry"):
        ImpactGraph(manifest, codebase).of("left-pad")


def test_a_manifest_only_change_is_scoped_to_what_changed(manifest, codebase):
    after = Manifest.parse(manifest_text().replace('size = 20', 'size = 21'))

    impact = ImpactGraph(after, codebase).changed(
        manifest, after, ["deploy/deps/manifest.toml",
                          "src/omnia_infer/engines/builds/pins.py"])

    assert impact.entries == ("binary:llamacpp-macos-arm64",)
    assert impact.full_suite is False
    assert impact.pytest_paths(("tests/architecture",)) == (
        *impact.tests, "tests/architecture")


def test_a_regenerated_lock_is_still_manifest_only(manifest, codebase):
    after = Manifest.parse(manifest_text("9" * 64))

    impact = ImpactGraph(after, codebase).changed(
        manifest, after, ["deploy/deps/manifest.toml",
                          "src/omnia_infer/engines/text/backends/mlx/locks/macos-arm64-metal.txt"])

    assert impact.entries == ("lock:mlx/macos-arm64-metal",)
    assert impact.full_suite is False


def test_added_and_removed_entries_count_as_changed(manifest, codebase):
    text = manifest_text()
    without_uv = text.replace('[[tool]]\nid = "uv"\nversion = "0.12.23"\nused_by = '
                              '["ci:locks"]\n', "")
    after = Manifest.parse(without_uv)

    graph = ImpactGraph(after, codebase)

    assert graph.changed(manifest, after, []).entries == ("tool:uv",)
    assert graph.changed(after, manifest, []).entries == ("tool:uv",)


def test_a_file_outside_the_manifest_runs_the_full_suite(manifest, codebase):
    impact = ImpactGraph(manifest, codebase).changed(manifest, manifest, ["README.md"])

    assert impact.entries == ()
    assert impact.full_suite is True
    assert impact.pytest_paths(("tests/architecture",)) is None


def test_no_manifest_before_runs_the_full_suite(manifest, codebase):
    impact = ImpactGraph(manifest, codebase).changed(None, manifest,
                                                     ["deploy/deps/manifest.toml"])

    assert impact.full_suite is True
    assert len(impact.entries) == len(manifest.entries())


def test_pytest_paths_keep_one_copy_each():
    impact = Impact(tests=("tests/architecture", "tests/x.py"))

    assert impact.pytest_paths(("tests/architecture", "tests/contracts")) == (
        "tests/architecture", "tests/x.py", "tests/contracts")


def test_the_codebase_resolves_modules_tests_and_jobs(codebase):
    assert codebase.module_file("omnia_infer.engines.text.backends.mlx.engine") is not None
    assert codebase.module_file("omnia_infer.nothing") is None
    assert codebase.tests_of("omnia_infer") == ()
    assert codebase.ci_jobs() == frozenset({"test", "locks", "kernels"})
