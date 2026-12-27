"""``Manifest``: the manifest read strictly (D39): unknown keys and tables, duplicate ids, bad
platforms, sha256 shapes and references are errors naming the row; lookups by ref, id and
name; ``lock_sha256_updated`` rewrites only the sha lines."""

from __future__ import annotations

import pytest

from omnia_infer.bootstrap.commands.tools.deps.manifest import (
    LockRow,
    Manifest,
    ManifestError,
    WeightsRow,
    lock_sha256_updated,
    package_name,
    split_platform,
)
from omnia_infer.core.errors import ConfigError
from tests.bootstrap.commands.tools.deps.conftest import manifest_text, sha


def _parse(extra: str = "", base: str = "") -> Manifest:
    return Manifest.parse((base or "schema = 1\n") + extra)


def _lock(**overrides: str) -> str:
    fields = {"engine": '"mlx"', "target": '"macos-arm64-metal"', "python": '"3.13"',
              "roots": '["mlx-lm"]', "exclude_newer": '"2026-12-06T20:16:50Z"',
              "lock_sha256": f'"{sha("b")}"', **overrides}
    return "\n[[lock]]\n" + "".join(f"{k} = {v}\n" for k, v in fields.items() if v)


def test_the_small_manifest_reads_every_kind():
    manifest = Manifest.parse(manifest_text())

    assert [entry.kind for entry in manifest.entries()] == [
        "tool", "tool", "python", "lock", "binary", "wheel", "wheel", "wheel", "wheel",
        "artifact", "artifact", "bundle", "source", "weights", "weights", "weights", "weights"]
    lock = manifest.locks("mlx")[0]
    assert lock.id == "mlx/macos-arm64-metal"
    assert lock.lock_path == "engines/text/backends/mlx/locks/macos-arm64-metal.txt"
    assert lock.no_emit == ("torch",)
    assert manifest.entry("artifact:gateway-worker-1.1.0-darwin-arm64").version == "1.1.0"
    piper = manifest.entry("weights:piper-x/onnx")
    assert isinstance(piper, WeightsRow) and piper.files[0].url.startswith("https://")


def test_a_manifest_error_is_a_config_error():
    assert issubclass(ManifestError, ConfigError)


@pytest.mark.parametrize("text, words", [
    ("schema = 2\n", "schema = 1"),
    ("schema = 1\n[[nope]]\nid = 'x'\n", "unknown table(s) nope"),
    ("schema = 1\nlock = 3\n", "array of tables"),
    ("schema = 1\n[[tool]]\nid = 'uv'\nversion = '1'\ncolour = 'red'\n", "unknown key(s) colour"),
    ("schema = 1\n[[tool]]\nid = 'uv'\n", "version is missing"),
    ("schema = 1\n[[tool]]\nid = 'uv'\nversion = 1\n", "expected str, not 1"),
    ("schema = 1\n[[tool]]\nid = 'uv'\nversion = '1'\nused_by = 'ci:x'\n", "list of strings"),
    ("schema = = 1\n", "manifest"),
])
def test_a_broken_manifest_is_refused_naming_the_row(text, words):
    with pytest.raises(ManifestError, match=words.replace("(", r"\(").replace(")", r"\)")):
        Manifest.parse(text)


def test_duplicate_ids_are_refused():
    tool = "\n[[tool]]\nid = 'uv'\nversion = '1'\n"
    with pytest.raises(ManifestError, match="used twice"):
        _parse(tool + tool)


@pytest.mark.parametrize("overrides, words", [
    ({"target": '"macos-arm64-tpu"'}, "not a platform"),
    ({"lock_sha256": '"ABC"'}, "not a sha256"),
    ({"exclude_newer": ""}, "needs exclude_newer"),
    ({"roots": "[]"}, "roots is empty"),
    ({"used_by": '["engine"]'}, "not <kind>:<name>"),
    ({"used_by": '["team:x"]'}, "not <kind>:<name>"),
    ({"generated": "1"}, "expected bool"),
])
def test_a_lock_row_is_checked(overrides, words):
    with pytest.raises(ManifestError, match=words):
        _parse(_lock(**overrides))


def test_a_lock_s_overrides_and_macos_target_are_read_and_checked():
    """vllm-metal's row (D42): an override replaces a root's own requirement, and a macOS
    floor is for a macOS target only."""
    row = _parse(_lock(overrides='["mlx-lm==0.32.2"]', macos_target='"15.0"')).locks()[0]
    assert (row.overrides, row.macos_target) == (("mlx-lm==0.32.2",), "15.0")
    with pytest.raises(ManifestError, match="macos_target is for a macos-\\* target"):
        _parse(_lock(target='"linux-x86_64-cuda"', macos_target='"15.0"'))


def test_a_hand_written_lock_needs_no_exclude_newer():
    manifest = _parse(_lock(exclude_newer="", generated="false"))

    assert manifest.locks()[0].generated is False


@pytest.mark.parametrize("row, words", [
    ("id = 'b'\nurl = 'https://x/y'\nsize = 0\nsha256 = '{a}'\nmember = 'm'", "above 0"),
    ("id = 'b'\nurl = 'https://x/y'\nsize = true\nsha256 = '{a}'\nmember = 'm'", "expected int"),
    ("id = 'b'\nurl = 'https://x/y'\nsize = 1\nsha256 = '{a}'", "needs member"),
    ("id = 'b'\nurl = 'https://x/y'\nsize = 1\nsha256 = '{a}'\nmember = 'm'\n"
     "platforms = ['beos-x86_64']", "not a platform"),
])
def test_a_binary_row_is_checked(row, words):
    with pytest.raises(ManifestError, match=words):
        _parse("\n[[binary]]\n" + row.format(a=sha("a")) + "\n")


@pytest.mark.parametrize("row, words", [
    ("origin = 'mine'", "origin is"),
    ("origin = 'ours'", "only for them"),
    ("source = 'kernels/'\ninstall_into = ['engine:mlx']", "only for them"),
    ("origin = 'ours'\nsource = 'kernels/'\ninstall_into = ['mlx']", "names engines"),
    ("origin = 'ours'\nsource = 'kernels/'\ninstall_into = ['wheel:x']", "or extras"),
    ("tested_with = ['mlx==1']", "for our own wheels"),
    ("enabled = false", "for our own wheels"),
    ("origin = 'ours'\nsource = 'k'\ninstall_into = ['engine:mlx']\ntested_with = ['mlx>=1']",
     "not <package>==<version>"),
])
def test_a_wheel_row_is_checked(row, words):
    base = f"id = 'w'\nurl = 'https://x/w.whl'\nsize = 1\nsha256 = '{sha('a')}'\n"
    with pytest.raises(ManifestError, match=words):
        _parse("\n[[wheel]]\n" + base + row + "\n")


def test_our_own_wheel_names_its_source_and_engines():
    base = f"id = 'w'\nurl = 'https://x/w.whl'\nsize = 1\nsha256 = '{sha('a')}'\n"
    manifest = _parse("\n[[wheel]]\n" + base + "origin = 'ours'\nsource = 'kernels/'\n"
                      "install_into = ['engine:mlx']\n")

    wheel = manifest.entry("wheel:w")
    assert wheel.install_into == ("engine:mlx",)
    assert (wheel.enabled, wheel.tested_with, wheel.filename) == (True, (), "w.whl")


def test_our_wheel_s_import_package_is_its_id_with_underscores():
    manifest = Manifest.parse(manifest_text())

    assert manifest.entry("wheel:omnia-ext-mlx").package == "omnia_ext_mlx"
    assert manifest.entry("wheel:omnia-ext-off").enabled is False


@pytest.mark.parametrize("row, words", [
    ("files = []", "files is empty"),
    ("files = [{ path = 'a', size = 1, sha256 = '{a}' }]", "need the row's repo"),
    ("repo = 'r/x'\nrevision = 'abc'\nfiles = [{ url = 'https://x/a', path = 'a', size = 1, "
     "sha256 = '{a}' }]", "no repo"),
    ("repo = 'r/x'\nrevision = 'abc'\nfiles = [{ path = '', size = 1, sha256 = '{a}' }]",
     "needs a path"),
    ("repo = 'r/x'\nrevision = 'abc'\nfiles = [{ path = 'a', size = 1, sha256 = 'x' }]",
     "not a sha256"),
    ("repo = 'r/x'\nrevision = 'abc'\nfiles = 3", "list of tables"),
])
def test_a_weights_row_is_checked(row, words):
    with pytest.raises(ManifestError, match=words):
        _parse("\n[[weights]]\nid = 'm/x'\n" + row.replace("{a}", sha("a")) + "\n")


def test_a_python_build_needs_its_version():
    row = (f"id = 'p'\nurl = 'https://x/p'\nsize = 1\nsha256 = '{sha('a')}'\nrelease = 'r'\n"
           "target = 't'\nversion = '3.13'\n")
    with pytest.raises(ManifestError, match="x.y.z version"):
        _parse("\n[[python]]\n" + row)


def test_entry_finds_by_ref_or_id_and_refuses_an_unknown_one():
    manifest = Manifest.parse(manifest_text())

    assert manifest.entry("binary:llamacpp-macos-arm64") is manifest.entry(
        "llamacpp-macos-arm64")
    with pytest.raises(KeyError):
        manifest.entry("nothing")


@pytest.mark.parametrize("name, refs", [
    ("mlx", ["lock:mlx/macos-arm64-metal"]),
    ("mlx-lm", ["lock:mlx/macos-arm64-metal"]),
    ("MLX_LM", ["lock:mlx/macos-arm64-metal"]),
    ("llamacpp", ["binary:llamacpp-macos-arm64"]),
    ("kokoro-82m", ["weights:kokoro-82m/model", "weights:kokoro-82m/voices"]),
    ("tool:uv", ["tool:uv"]),
    ("nothing", []),
])
def test_find_stands_a_name_for_its_entries(name, refs):
    assert [e.ref for e in Manifest.parse(manifest_text()).find(name)] == refs


def test_of_kind_is_exact():
    manifest = Manifest.parse(manifest_text())

    assert [row.engine for row in manifest.of_kind(LockRow)] == ["mlx"]


@pytest.mark.parametrize("key, parts", [
    ("macos-arm64", ("macos", "arm64", "cpu")),
    ("linux-x86_64-cuda", ("linux", "x86_64", "cuda")),
])
def test_split_platform(key, parts):
    assert split_platform(key) == parts


@pytest.mark.parametrize("requirement, name", [
    ("misaki[en]", "misaki"), ("faster-whisper>=1.1,<2", "faster-whisper"),
    ("Huggingface_Hub==0.36.*", "huggingface-hub"), ("torch", "torch"),
])
def test_package_name(requirement, name):
    assert package_name(requirement) == name


def test_lock_sha256_updated_rewrites_only_the_named_rows():
    text = manifest_text("0" * 64)

    updated = lock_sha256_updated(text, {"mlx/macos-arm64-metal": sha("9"),
                                         "gone/linux-x86_64": sha("8")})

    assert updated == text.replace("0" * 64, sha("9"))
    assert Manifest.parse(updated).locks()[0].lock_sha256 == sha("9")


def test_a_lock_digest_ignores_crlf_line_ends():
    assert LockRow.digest(b"a\r\nb\r\n") == LockRow.digest(b"a\nb\n")


def test_read_names_a_missing_file(tmp_path):
    with pytest.raises(ManifestError, match="cannot read"):
        Manifest.read(tmp_path / "none.toml")


_KIT = ("\n[[bundle]]\nid = 'kit'\nurl = 'https://x/omnia-infer-1.1.0-macos-arm64.zip'\n"
        "version = '1.1.0'\nplatform = 'macos-arm64'\n")


def _bundled(**overrides: str) -> str:
    fields = {"id": "'worker'", "size": "1", "sha256": f"'{sha('a')}'", "version": "'1.1.0'",
              "platforms": "['macos-arm64']", "bundle": "'kit'", "path": "'bin/worker'",
              **overrides}
    return "\n[[artifact]]\n" + "".join(f"{k} = {v}\n" for k, v in fields.items() if v)


def test_a_bundled_file_needs_no_url_and_is_listed_by_its_kit():
    manifest = _parse(_KIT + _bundled() + _bundled(id="'w2'", path="'wheels/w2.whl'"))

    assert [member.path for member in manifest.members("kit")] == ["bin/worker",
                                                                   "wheels/w2.whl"]
    assert manifest.entry("artifact:worker").filename == "worker"
    assert manifest.entry("bundle:kit").platform == "macos-arm64"


@pytest.mark.parametrize("rows, words", [
    (_bundled(), "names no \\[\\[bundle\\]\\]"),
    (_KIT + _bundled(platforms="['linux-x86_64']"), "not its bundle's macos-arm64"),
    (_KIT + _bundled(platforms=""), "not its bundle's"),
    (_KIT + _bundled(version="'1.2.0'"), "is not its bundle's 1.1.0"),
    (_KIT + _bundled() + _bundled(id="'w2'"), "a second file at bin/worker"),
    (_KIT + _bundled(path=""), "bundle and path come together"),
    (_KIT + _bundled(bundle="", path=""), "url is missing"),
    (_KIT + _bundled(path="'../outside'"), "not a relative path inside"),
    (_KIT + _bundled(path="'/abs/worker'"), "not a relative path inside"),
    (_KIT.replace("'macos-arm64'", "'macos-arm64-metal'"), "one <os>-<arch>, no accelerator"),
    (_KIT.replace("version = '1.1.0'\n", ""), "version is missing"),
])
def test_a_bundled_file_and_its_kit_are_checked(rows, words):
    with pytest.raises(ManifestError, match=words):
        _parse(rows)


def test_an_upstream_wheel_never_ships_in_a_kit():
    wheel = (f"\n[[wheel]]\nid = 'w'\nsize = 1\nsha256 = '{sha('a')}'\n"
             "platforms = ['macos-arm64']\nbundle = 'kit'\npath = 'wheels/w.whl'\n")
    with pytest.raises(ManifestError, match="only our own wheels ship in a bundle"):
        _parse(_KIT + wheel)


def test_this_repository_s_kits_hold_the_gateway_worker_and_our_wheels():
    from pathlib import Path

    from omnia_infer import __version__
    from omnia_infer.bootstrap.commands.tools.deps.manifest import BundleRow

    manifest = Manifest.read(Path(__file__).resolve().parents[5] / Manifest.DEFAULT_PATH)
    kits = {row.platform: [member.id for member in manifest.members(row.id)]
            for row in manifest.of_kind(BundleRow)}

    assert kits == {"linux-x86_64": [f"gateway-worker-{__version__}-linux-amd64", "omnia-ext-vllm"],
                    "macos-arm64": [f"gateway-worker-{__version__}-darwin-arm64", "omnia-ext-mlx",
                                    "omnia-kernels"],
                    "windows-x86_64": [f"gateway-worker-{__version__}-windows-amd64"]}


def test_our_wheel_installed_through_an_extra_is_published():
    base = (f"id = 'kv'\nsize = 1\nsha256 = '{sha('a')}'\norigin = 'ours'\n"
            "source = 'native/rust/kv-keys'\nversion = '0.1.0'\ninstall_into = ['extra:kv']\n")
    with pytest.raises(ManifestError, match="needs its url"):
        _parse("\n[[wheel]]\n" + base + "bundle = 'k'\npath = 'wheels/x.whl'\n")

    wheel = _parse("\n[[wheel]]\n" + base + "url = 'https://x/omnia_infer_kv-0.1.0-cp310-abi3-"
                   "win_amd64.whl'\n").entry("wheel:kv")
    assert (wheel.extras, wheel.engines, wheel.distribution) == (("kv",), (), "omnia-infer-kv")
