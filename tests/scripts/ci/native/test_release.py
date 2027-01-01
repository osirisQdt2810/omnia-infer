"""``scripts/ci/native/release`` (D39): a module's ``[release]`` table read strictly, what one tag
releases (omnia-infer's own tag: the kits; a module's own tag: its PyPI files), and the
``bundles`` command (each module's bundle commands, then the kits)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.check.runner import Outcome
from scripts.ci.native.descriptor import OSES, DescriptorError
from scripts.ci.native.release.commands import ReleaseCommands
from scripts.ci.native.release.plan import ReleaseError, ReleasePlan, ReleaseTag
from scripts.ci.native.release.spec import ReleaseSpec, ReleaseSpecError
from tests.scripts.conftest import WHEEL, WORKER, kit_manifest

ROOT = Path(__file__).resolve().parents[4]

BUNDLED = '''toolchain = "go"
os = ["ubuntu"]
[release]
bundle = ['cp worker "$OMNIA_CI_DIST/"']
'''
PYPI = '''toolchain = "rust"
os = ["ubuntu", "macos"]
[release.pypi]
builder = "maturin"
tag = "kv-keys"
sdist = true
targets = [{ os = "macos", target = "aarch64-apple-darwin" },
           { os = "ubuntu", target = "x86_64-unknown-linux-gnu", manylinux = "2_28" }]
'''


def write(root: Path, folder: str, text: str) -> None:
    (root / folder).mkdir(parents=True, exist_ok=True)
    (root / folder / "ci.toml").write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    write(tmp_path, "native/go/worker", BUNDLED)
    write(tmp_path, "native/rust/kv-keys", PYPI)
    write(tmp_path, "native/go/plain", 'toolchain = "python"\nos = ["ubuntu"]\n')
    (tmp_path / "src" / "omnia_infer").mkdir(parents=True)
    (tmp_path / "src" / "omnia_infer" / "__init__.py").write_text('__version__ = "1.1.0"\n')
    return tmp_path


# ---- the [release] table ---------------------------------------------------------------------

def test_the_checkouts_descriptors_release_the_kits_and_kv_keys_on_its_own_tag():
    catalog = ModuleCatalog.discover(ROOT)
    releases = {module.name: module.release for module in catalog.modules()}

    assert releases["native/go/gateway-worker"].bundle
    assert releases["extensions"] is None, "it ships inside omnia-infer's own wheel"
    kv = releases["native/rust/kv-keys"]
    assert (kv.bundle, kv.pypi.tag, kv.pypi.sdist) == ((), "kv-keys", True)
    assert {target.os for target in kv.pypi.targets} == set(OSES)
    tinyasr = releases["native/rust/tinyasr"]
    assert (tinyasr.pypi, tinyasr.github.tag, tinyasr.github.sdist) == (None, "tinyasr", False)
    assert {target.os for target in tinyasr.github.targets} == set(OSES)


@pytest.mark.parametrize("data, words", [
    ({}, "release is a table"),
    ({"bundle": "make"}, "bundle is a list"),
    ({"deploy": []}, "release is a table"),
    ({"pypi": {"builder": "setuptools", "targets": []}}, "builder must be"),
    ({"pypi": {"builder": "maturin", "targets": []}}, "targets a non-empty list"),
    ({"pypi": {"builder": "maturin", "tag": "v2", "targets": [{"os": "ubuntu", "target": "x"}]}},
     "not starting with v"),
    ({"pypi": {"builder": "maturin", "targets": [{"os": "plan9", "target": "x"}]}},
     "a target is"),
    ({"github": {"builder": "maturin", "targets": [{"os": "ubuntu", "target": "x"}]}},
     "tag is required"),
])
def test_a_broken_release_table_is_refused(data, words):
    with pytest.raises(ReleaseSpecError, match=words):
        ReleaseSpec.parse(data, OSES)


def test_a_broken_release_table_fails_discovery(tmp_path):
    write(tmp_path, "native/go/x", 'toolchain = "go"\nos = ["ubuntu"]\n[release]\nbundle = 1\n')

    with pytest.raises(DescriptorError, match="native/go/x/ci.toml: release: bundle"):
        ModuleCatalog.discover(tmp_path)


# ---- what a tag releases ---------------------------------------------------------------------

@pytest.mark.parametrize("tag, prefix, version", [
    ("v1.1.0", "", "1.1.0"), ("kv-keys-v0.1.0", "kv-keys", "0.1.0"),
    ("v1.2.0rc1", "", "1.2.0rc1")])
def test_a_tag_is_omnia_infers_or_a_modules_own(tag, prefix, version):
    assert ReleaseTag.parse(tag) == ReleaseTag(prefix, version)


@pytest.mark.parametrize("tag", ["release-1", "vnext", "kv-keys"])
def test_a_tag_of_neither_shape_is_refused(tag):
    with pytest.raises(ReleaseError, match="neither"):
        ReleaseTag.parse(tag)


def test_omnia_infers_tag_builds_the_kits_and_names_their_toolchains(repo):
    plan = ReleasePlan(ModuleCatalog.discover(repo), ReleaseTag.parse("v1.1.0"), "1.1.0")

    assert [module.name for module in plan.bundled] == ["native/go/worker"]
    assert plan.outputs() == {"version": "1.1.0", "matrix": "[]", "pypi": "false",
                              "github": "false", "bundles": "true", "go": "true", "rust": "false"}


def test_a_modules_own_tag_builds_its_pypi_files_only(repo):
    plan = ReleasePlan(ModuleCatalog.discover(repo), ReleaseTag.parse("kv-keys-v0.1.0"))

    assert plan.bundled == []
    assert [(entry["os"], entry["target"], entry["manylinux"], entry["command"], entry["args"])
            for entry in plan.matrix()] == [
        ("macos", "aarch64-apple-darwin", "auto", "build", "--release --out dist"),
        ("ubuntu", "x86_64-unknown-linux-gnu", "2_28", "build", "--release --out dist"),
        ("ubuntu", "", "auto", "sdist", "--out dist")]
    assert {entry["artifact"] for entry in plan.matrix()} == {
        "pypi-native-rust-kv-keys-aarch64-apple-darwin",
        "pypi-native-rust-kv-keys-x86_64-unknown-linux-gnu", "pypi-native-rust-kv-keys-sdist"}
    assert plan.outputs()["pypi"] == "true"


def test_a_modules_github_wheels_go_to_its_own_tags_release_and_not_to_pypi(repo):
    write(repo, "native/rust/tinyasr", PYPI.replace("release.pypi", "release.github")
          .replace("kv-keys", "tinyasr").replace("sdist = true\n", ""))
    plan = ReleasePlan(ModuleCatalog.discover(repo), ReleaseTag.parse("tinyasr-v0.1.0"))

    assert {entry["artifact"] for entry in plan.matrix()} == {
        "github-native-rust-tinyasr-aarch64-apple-darwin",
        "github-native-rust-tinyasr-x86_64-unknown-linux-gnu"}
    outputs = plan.outputs()
    assert (outputs["pypi"], outputs["github"], outputs["bundles"]) == ("false", "true", "false")


def test_a_tag_that_is_not_the_packages_version_or_releases_nothing_is_refused(repo):
    catalog = ModuleCatalog.discover(repo)
    with pytest.raises(ReleaseError, match="the tag is v1.2.0, the package 1.1.0"):
        ReleasePlan(catalog, ReleaseTag.parse("v1.2.0"), ReleasePlan.package_version(repo))
    with pytest.raises(ReleaseError, match="no module releases on a nope tag"):
        ReleasePlan(catalog, ReleaseTag.parse("nope-v1.0.0"))


def test_a_module_tags_files_must_carry_its_version(repo, tmp_path):
    plan = ReleasePlan(ModuleCatalog.discover(repo), ReleaseTag.parse("kv-keys-v0.1.0"))
    files = [tmp_path / "omnia_infer_kv-0.1.0-cp310-abi3-macosx_11_0_arm64.whl",
             tmp_path / "omnia_infer_kv-0.1.0.tar.gz", tmp_path / "omnia_infer_kv-0.2.0.tar.gz"]

    assert plan.misnamed(files) == ["omnia_infer_kv-0.2.0.tar.gz"]


# ---- the bundles command ------------------------------------------------------------------

def test_the_bundles_command_runs_each_modules_bundle_commands_then_builds_the_kits(
        repo, tmp_path, monkeypatch, package_wheel):
    ran = []

    class Runner:
        def run(self, module, stages, extra_env):
            ran.append((module.name, [c.run for _, cs in stages for c in cs]))
            Path(extra_env["OMNIA_CI_DIST"], "worker").write_bytes(WORKER)
            Path(extra_env["OMNIA_CI_DIST"], "x.whl").write_bytes(WHEEL)
            return Outcome(module.name, True, 0.0)

    commands = ReleaseCommands(repo, ModuleCatalog.discover(repo))
    monkeypatch.setattr(commands, "_package_wheel", lambda folder: package_wheel)
    monkeypatch.setattr(commands, "_manifest", kit_manifest)

    assert commands.bundles("1.1.0", tmp_path / "dist", runner=Runner()) == 0
    assert ran == [("native/go/worker", ['cp worker "$OMNIA_CI_DIST/"'])]
    assert sorted(p.name for p in (tmp_path / "dist").iterdir()) == [
        "SHA256SUMS", "omnia-infer-1.1.0-linux-x86_64.zip", "omnia-infer-1.1.0-macos-arm64.zip"]


def test_the_bundles_command_stops_at_a_failing_module(repo, tmp_path):
    class Failing:
        def run(self, module, stages, extra_env):
            return Outcome(module.name, False, 0.0, "bundle", "boom")

    commands = ReleaseCommands(repo, ModuleCatalog.discover(repo))
    assert commands.bundles("1.1.0", tmp_path / "dist", runner=Failing()) == 1
    assert not (tmp_path / "dist").exists()
