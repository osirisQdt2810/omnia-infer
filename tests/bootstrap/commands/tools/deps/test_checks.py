"""``DepsCheck``: a repository in step with its manifest has no finding, and each rule reports
its own planted violation (D39); ``VersionSpec`` checks a pin against its root's clauses."""

from __future__ import annotations

import hashlib

import pytest

from omnia_infer.bootstrap.commands.tools.deps.checks import DepsCheck, VersionSpec
from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest, ManifestError
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer
from tests.bootstrap.commands.tools.deps.conftest import LOCK_TEXT, manifest_text

_LOCK = "src/omnia_infer/engines/text/backends/mlx/locks/macos-arm64-metal.txt"


def _findings(repo, codebase, text=None):
    manifest = Manifest.parse(text) if text is not None else Manifest.read(
        repo / Manifest.DEFAULT_PATH)
    return [(f.entry, f.message) for f in DepsCheck().run(manifest, codebase)]


def test_a_repository_in_step_has_no_finding(repo, codebase):
    assert _findings(repo, codebase) == []


def test_a_hand_edited_generated_module_is_reported(repo, codebase):
    path = repo / PinsRenderer.LLAMACPP
    path.write_text(path.read_text().replace("20,", "21,"))

    assert _findings(repo, codebase) == [
        (PinsRenderer.LLAMACPP, "differs from the manifest: run `omnia-infer deps generate` "
                                "(never edit a generated file by hand)")]


def test_a_missing_generated_module_is_reported(repo, codebase):
    (repo / PinsRenderer.TTS).unlink()

    assert [entry for entry, _ in _findings(repo, codebase)] == [PinsRenderer.TTS]


def test_a_manifest_the_renderer_refuses_is_one_finding(repo, codebase):
    text = manifest_text().replace("voices/af_heart.pt", "af_heart.pt")

    assert _findings(repo, codebase, text)[0][0] == "manifest"


def test_a_stale_lock_sha256_is_reported(repo, codebase):
    (repo / _LOCK).write_text(LOCK_TEXT + "# changed\n")

    assert _findings(repo, codebase) == [("lock:mlx/macos-arm64-metal", "lock_sha256 is not the "
                                          "lock file's: run `omnia-infer deps generate` after "
                                          "regenerating the lock")]


def test_a_missing_lock_is_reported(repo, codebase):
    (repo / _LOCK).unlink()

    assert "is missing" in _findings(repo, codebase)[0][1]


@pytest.mark.parametrize("roots, no_emit, words", [
    ('["numpy"]', '["torch"]', "the root 'numpy' is not pinned in its lock"),
    ('["mlx-lm>=0.30"]', '["torch"]', "the lock pins mlx-lm==0.29.0, outside 'mlx-lm>=0.30'"),
    ('["mlx-lm>=0.28,<1"]', '["mlx"]', "no_emit names 'mlx', yet the lock pins it"),
])
def test_a_lock_that_breaks_its_roots_is_reported(repo, codebase, roots, no_emit, words):
    text = manifest_text().replace('roots = ["mlx-lm>=0.28,<1"]', f"roots = {roots}").replace(
        'no_emit = ["torch"]', f"no_emit = {no_emit}")
    (repo / Manifest.DEFAULT_PATH).write_text(text)

    assert ("lock:mlx/macos-arm64-metal", words) in _findings(repo, codebase)


@pytest.mark.parametrize("root, found", [
    ("vllm @ https://example.org/vllm-1-py3-none-any.whl", True),
    ("vllm @ https://example.org/vllm-2-py3-none-any.whl", False),
])
def test_a_direct_url_root_is_pinned_by_its_own_url(repo, codebase, root, found):
    """vllm-metal's wheels are on no index (D42): the lock pins them by URL and hash."""
    lock = LOCK_TEXT + "vllm @ https://example.org/vllm-1-py3-none-any.whl \\\n" \
        "    --hash=sha256:22\n"
    (repo / _LOCK).write_text(lock)
    text = manifest_text(hashlib.sha256(lock.encode()).hexdigest()).replace(
        'roots = ["mlx-lm>=0.28,<1"]', f'roots = ["mlx-lm>=0.28,<1", "{root}"]')

    findings = _findings(repo, codebase, text)
    assert ((("lock:mlx/macos-arm64-metal", f"the root {root!r} is not pinned in its lock")
             in findings) is not found)


def test_a_lock_that_does_not_record_its_index_is_reported(repo, codebase):
    text = manifest_text().replace('python = "3.13"', 'python = "3.13"\nextra_index = '
                                                      '"https://download.pytorch.org/whl/cpu"')

    assert ("lock:mlx/macos-arm64-metal", "the lock does not record its index "
            "https://download.pytorch.org/whl/cpu") in _findings(repo, codebase, text)


def test_a_hand_written_lock_is_checked_by_its_sha256_only(repo, codebase):
    text = manifest_text().replace('roots = ["mlx-lm>=0.28,<1"]', 'roots = ["numpy"]').replace(
        'used_by = ["engine:mlx"]', 'used_by = ["engine:mlx"]\ngenerated = false')

    assert _findings(repo, codebase, text) == []


def test_a_lock_file_without_a_row_is_reported(repo, codebase):
    orphan = repo / "src/omnia_infer/engines/tts/backends/piper/locks/linux-x86_64-cpu.txt"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("")

    assert _findings(repo, codebase) == [("engines/tts/backends/piper/locks/linux-x86_64-cpu.txt",
                                          "a lock file no [[lock]] row describes")]


@pytest.mark.parametrize("reference", [
    "engine:nope", "model:nope", "module:omnia_infer.nope", "test:tests/nope.py", "ci:nope"])
def test_an_unresolved_reference_is_reported(repo, codebase, reference):
    text = manifest_text().replace('used_by = ["ci:locks"]', f'used_by = ["{reference}"]')

    assert _findings(repo, codebase, text) == [
        ("tool:uv", f"used_by '{reference}' names no such {reference.split(':')[0]}")]


def test_an_unresolved_install_into_is_reported(repo, codebase):
    text = manifest_text() + (f'\n[[wheel]]\nid = "ours"\norigin = "ours"\nsource = "kernels/"\n'
                              f'install_into = ["extra:nope"]\nurl = "https://x/o.whl"\n'
                              f'size = 1\nsha256 = "{"2" * 64}"\n')

    assert ("wheel:ours", "used_by 'extra:nope' names no such extra") in _findings(
        repo, codebase, text)


@pytest.mark.parametrize("before, after", [
    ("https://example.org/llama-b1", "file:///Users/learner/llama-b1"),
    ("https://example.org/x.onnx", "http://example.org/x.onnx"),
    ("https://example.org/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip",
     "http://example.org/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip"),
])
def test_a_url_that_is_not_https_is_reported(repo, codebase, before, after):
    findings = _findings(repo, codebase, manifest_text().replace(before, after))

    assert any("is not an https:// URL" in message for _, message in findings)


@pytest.mark.parametrize("branch", ["resolve/main", "HEAD", "raw/master"])
def test_an_address_on_a_branch_is_reported(repo, codebase, branch):
    """Its file is replaced one day, and then no pin fits it any more."""
    findings = _findings(repo, codebase, manifest_text().replace(
        "https://example.org/x.onnx", f"https://example.org/{branch}/x.onnx"))

    assert any("names a branch" in message for _, message in findings)


@pytest.mark.parametrize("spec, version, admitted", [
    (">=1.1,<2", "1.2.0", True), (">=1.1,<2", "2.0", False), ("", "9", True),
    ("==2.9.1", "2.9.1+cu126", True), ("==4.57.*", "4.57.3", True), ("==4.57.*", "4.58.0", False),
    ("!=4.57.*", "4.58.0", True), ("~=1.4", "1.9", True), ("~=1.4.2", "1.5.0", False),
    ("!=1.0", "1.0.0", False), (">1", "1.0.1", True), ("<=2", "2.0.0", True),
])
def test_a_version_spec_admits_what_pep_440_does(spec, version, admitted):
    assert VersionSpec(spec).admits(version) is admitted


def test_a_requirement_spec_skips_the_name_and_extras():
    assert VersionSpec.of_requirement("misaki[en]>=0.9").admits("0.9.4")
    assert VersionSpec.of_requirement("torch").clauses == []


def test_a_clause_that_is_not_one_is_refused():
    with pytest.raises(ManifestError, match="not a version clause"):
        VersionSpec("@ https://x")


def test_an_extension_never_tested_with_a_locks_pin_is_reported(repo, codebase):
    listed = repo / "extensions/omnia_ext/mlx/extension.toml"
    listed.parent.mkdir(parents=True, exist_ok=True)
    text = ('engine = "mlx"\nplatforms = ["macos-arm64-metal"]\n[tested_with]\n'
            'mlx = ["0.30.1"]\nmlx-lm = ["0.28.9", "0.29.0"]\n')
    listed.write_text(text, encoding="utf-8")
    assert _findings(repo, codebase) == []

    listed.write_text(text.replace(', "0.29.0"', ""), encoding="utf-8")
    assert _findings(repo, codebase) == [
        ("extensions/omnia_ext/mlx/extension.toml",
         "lock:mlx/macos-arm64-metal pins mlx-lm==0.29.0, which it was never tested with: run "
         "extensions/tests with that lock, then add the version to tested_with")]


def test_our_wheel_s_source_must_have_a_pyproject(repo, codebase):
    (repo / "kernels/pyproject.toml").unlink()

    assert ("wheel:kv", "its source 'kernels' has no pyproject.toml") in _findings(
        repo, codebase, manifest_text() + _kv_wheel())


def _kv_wheel(install_into: str = "extra:kv") -> str:
    return (f'\n[[wheel]]\nid = "kv"\norigin = "ours"\nversion = "0.1.0"\nsource = "kernels"\n'
            f'url = "https://x/omnia_infer_kv-0.1.0-cp310-abi3-win_amd64.whl"\nsize = 1\n'
            f'sha256 = "{"2" * 64}"\ninstall_into = ["{install_into}"]\n')


@pytest.mark.parametrize("requirement, finding", [
    ("omnia-infer-kv==0.1.*", None),
    ("omnia_infer_kv>=0.1,<0.2", None),
    ("omnia-infer-kv==0.2.*", "the [kv] extra asks for 'omnia-infer-kv==0.2.*', which leaves "
                              "out 0.1.0"),
    ("tokenizers>=0.22", "the [kv] extra does not name omnia-infer-kv"),
])
def test_an_extra_admits_the_version_of_the_wheel_it_installs(repo, codebase, requirement,
                                                              finding):
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "x"\n[project.optional-dependencies]\nkv = ["{requirement}"]\n')

    found = _findings(repo, codebase, manifest_text() + _kv_wheel())

    assert found == ([] if finding is None else [("wheel:kv", finding)])


def test_a_wheel_installed_through_a_missing_extra_is_reported(repo, codebase):
    assert _findings(repo, codebase, manifest_text() + _kv_wheel("extra:nope")) == [
        ("wheel:kv", "used_by 'extra:nope' names no such extra")]
