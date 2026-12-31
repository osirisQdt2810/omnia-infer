"""``PinsRenderer``: the generated modules' text (D39) is deterministic (the same manifest, in
any row order, gives the same bytes), matches a golden render of the small manifest, runs as
Python and holds exactly the manifest's values."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest, ManifestError
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer
from tests.bootstrap.commands.tools.deps.conftest import manifest_text, sha

GOLDEN = Path(__file__).with_name("render_golden")


def _rows_reversed(text: str) -> str:
    """``text`` with its rows in reverse order (a row's ``[[weights.files]]`` stays in it)."""
    head, *rows = re.split(r"\n\n(?=\[\[(?!weights\.files))", text)
    return "\n\n".join([head, *reversed(rows)])


def test_the_render_matches_its_golden():
    rendered = PinsRenderer().render(Manifest.parse(manifest_text()))
    for path, text in rendered.items():
        golden = GOLDEN / (path.removeprefix("src/omnia_infer/").replace("/", "_") + ".txt")
        if os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1":
            golden.parent.mkdir(exist_ok=True)
            golden.write_text(text)
        assert text == golden.read_text(), f"{path}: rerun with OMNIA_INFER_UPDATE_GOLDEN=1"


def test_row_order_does_not_change_a_byte():
    text = manifest_text()
    assert _rows_reversed(text) != text

    assert (PinsRenderer().render(Manifest.parse(_rows_reversed(text)))
            == PinsRenderer().render(Manifest.parse(text)))


def test_every_generated_module_runs_and_holds_the_manifests_values():
    rendered = PinsRenderer().render(Manifest.parse(manifest_text()))
    engines: dict = {}
    exec(compile(rendered[PinsRenderer.ENGINES], "pins.py", "exec"), engines)
    llamacpp: dict = {}
    exec(compile(rendered[PinsRenderer.LLAMACPP], "llamacpp_pins.py", "exec"), llamacpp)
    weights: dict = {}
    exec(compile(rendered[PinsRenderer.WEIGHTS], "weights.py", "exec"), weights)
    tts: dict = {}
    exec(compile(rendered[PinsRenderer.TTS], "tts_pins.py", "exec"), tts)

    binary = llamacpp["BINARIES"]["llamacpp-macos-arm64"]
    assert (binary.url, binary.sha256, binary.archive_bytes, binary.binary_path) == (
        "https://example.org/llama-b1-bin-macos-arm64.tar.gz", sha("c"), 20,
        "llama-b1/llama-server")
    assert engines["GPU_LIBS"]["cublas-linux-x86_64"].version == "12.8"
    version, builds = engines["PYTHON_BUILDS"][(3, 13)]
    assert version == "3.13.18"
    assert builds["aarch64-apple-darwin"][1:] == (10, sha("a"))
    voice = weights["WEIGHTS"]["kokoro-82m/voices"][0]
    assert voice.url == "https://huggingface.co/hexgrad/Kokoro-82M/resolve/abc123/voices/af_heart.pt"
    piper = weights["WEIGHTS"]["piper-x/onnx"][0]
    assert (piper.url, piper.path) == ("https://example.org/x.onnx?download=true", "x.onnx")
    assert tts["REVISION"] == "abc123"
    assert tts["VOICE_FILES"] == {"af_heart": (6, sha("f"))}
    assert tts["MODEL_FILES"] == {"config.json": (5, sha("e")), "kokoro.pth": (8, sha("3"))}
    assert (tts["CONFIG_FILE"], tts["CHECKPOINT_FILE"]) == ("config.json", "kokoro.pth")
    gateway: dict = {}
    exec(compile(rendered[PinsRenderer.GATEWAY_WORKER], "gateway_pins.py", "exec"), gateway)
    worker = gateway["GATEWAY_WORKER"]["macos-arm64"]
    assert (worker.version, worker.path, worker.sha256, worker.size) == (
        "1.1.0", "bin/gateway-worker-1.1.0-darwin-arm64", sha("2"), 9)
    assert worker.name == "gateway-worker-1.1.0-darwin-arm64"
    assert worker.bundle is gateway["BUNDLES"]["omnia-infer-1.1.0-macos-arm64"]
    assert worker.bundle.url == "https://example.org/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip"
    embeddings: dict = {}
    exec(compile(rendered[PinsRenderer.EMBEDDINGS], "embeddings_pins.py", "exec"), embeddings)
    assert embeddings["MODEL_FILES"] == {"all-minilm-l6-v2": {
        "tokenizer.json": (9, sha("9")), "onnx/model.onnx": (11, sha("2"))}}


def test_other_artifacts_and_sources_are_listed_apart_from_the_gateway_worker():
    engines: dict = {}
    exec(compile(PinsRenderer().render(Manifest.parse(manifest_text()))[PinsRenderer.ENGINES],
                 "pins.py", "exec"), engines)

    assert engines["ARTIFACTS"] == {"other-artifact": (
        "https://example.org/v1.1.0/other-artifact.tar.gz", 43, sha("7"))}, (
        "the gateway worker's rows are GATEWAY_WORKER's")
    assert engines["SOURCES"]["upstream-src"][1:] == (44, sha("8"))


def test_a_sentence_model_s_files_sit_at_its_folder_s_root():
    text = manifest_text().replace('revision = "def456"', 'revision = "def456"\nfolder = "x"')

    with pytest.raises(ManifestError, match="a sentence model's files"):
        PinsRenderer().render(Manifest.parse(text))


def test_every_line_fits_the_line_width():
    rendered = PinsRenderer().render(Manifest.parse(manifest_text().replace(
        "example.org/", "example.org/" + "a-long-folder/" * 9)))

    assert all(len(line) <= 100 for text in rendered.values() for line in text.splitlines())


def test_modules_of_names_where_an_entry_is_rendered():
    manifest = Manifest.parse(manifest_text())
    renderer = PinsRenderer()

    assert renderer.modules_of(manifest.entry("llamacpp-macos-arm64")) == (
        "omnia_infer.engines.text.backends.llamacpp.pins",)
    assert renderer.modules_of(manifest.entry("kokoro-82m/voices")) == (
        "omnia_infer.library.catalog.entries.weights",
        "omnia_infer.engines.tts.backends.kokoro.worker.pins")
    assert renderer.modules_of(manifest.entry("mlx/macos-arm64-metal")) == ()
    for ref in ("artifact:other-artifact", "source:upstream-src"):
        assert renderer.modules_of(manifest.entry(ref)) == ("omnia_infer.engines.builds.pins",)
    assert renderer.modules_of(manifest.entry("all-minilm-l6-v2/onnx")) == (
        "omnia_infer.library.catalog.entries.weights",
        "omnia_infer.engines.embeddings.backends.sentence_onnx.worker.pins")
    for ref in ("gateway-worker-1.1.0-darwin-arm64", "bundle:omnia-infer-1.1.0-macos-arm64"):
        assert renderer.modules_of(manifest.entry(ref)) == (
            "omnia_infer.gateway.workers.go.pins",)


@pytest.mark.parametrize("before, after, words", [
    ('platforms = ["macos-arm64"]', 'platforms = ["macos-arm64", "macos-arm64-metal"]',
     "names one platform"),
    ('version = "1.1.0"\nplatforms = ["macos-arm64"]', 'platforms = ["macos-arm64"]',
     "names one platform, its version"),
    ('bundle = "omnia-infer-1.1.0-macos-arm64"\npath = "bin/', 'source2 = "bin/',
     "unknown key"),
])
def test_a_gateway_worker_build_names_one_platform_and_its_version(before, after, words):
    with pytest.raises(ManifestError, match=words):
        PinsRenderer().render(Manifest.parse(manifest_text().replace(before, after)))


def test_a_second_gateway_worker_for_one_platform_is_refused():
    text = manifest_text()
    row = text[text.index("[[artifact]]"):text.index("[[bundle]]")]
    with pytest.raises(ManifestError, match="a second gateway worker"):
        PinsRenderer().render(Manifest.parse(text + "\n" + row.replace(
            'id = "gateway-worker-1.1.0-darwin-arm64"', 'id = "gateway-worker-b"').replace(
            'path = "bin/', 'path = "bin/b-')))


def test_two_versions_of_one_python_minor_are_refused():
    text = manifest_text()
    extra = text[text.index("[[python]]"):text.index("[[lock]]")].replace(
        "aarch64-apple-darwin", "x86_64-apple-darwin").replace("3.13.18", "3.13.17").replace(
        "cpython-3.13-x86", "cpython-3.13b-x86")

    with pytest.raises(ManifestError, match="one version per minor"):
        PinsRenderer().render(Manifest.parse(text + "\n" + extra))


def test_kokoro_voices_must_be_voice_files():
    text = manifest_text().replace("voices/af_heart.pt", "af_heart.pt")

    with pytest.raises(ManifestError, match="voices/<voice>.pt"):
        PinsRenderer().render(Manifest.parse(text))


@pytest.mark.parametrize("before, after, words", [
    ('path = "kokoro.pth"', 'path = "kokoro.bin"', "exactly one checkpoint"),
    ('path = "config.json"', 'path = "sub/config.json"', "exactly one config"),
    ('revision = "abc123"\nused_by = ["model:kokoro-82m"]\nfiles = [\n  { path = "config',
     'revision = "abc123"\nfolder = "k"\nused_by = ["model:kokoro-82m"]\nfiles = [\n'
     '  { path = "config', "no folder"),
    ('revision = "abc123"\nused_by = ["model:kokoro-82m"]\nfiles = [\n  { path = "voices',
     'revision = "abc123"\nfolder = "k"\nused_by = ["model:kokoro-82m"]\nfiles = [\n'
     '  { path = "voices', "no folder"),
])
def test_kokoro_names_the_files_its_worker_loads(before, after, words):
    text = manifest_text()
    assert before in text

    with pytest.raises(ManifestError, match=words):
        PinsRenderer().render(Manifest.parse(text.replace(before, after, 1)))


def test_the_rust_toolchain_comes_from_the_rust_tool_row():
    text = manifest_text()
    rendered = PinsRenderer().render(Manifest.parse(text))
    for path in PinsRenderer.RUST:
        assert 'channel = "1.100.1"' in rendered[path]
    without = text.replace('[[tool]]\nid = "rust"\nversion = "1.100.1"\n', "", 1)

    with pytest.raises(ManifestError, match=r"\[\[tool\]\] rust"):
        PinsRenderer().render(Manifest.parse(without))


def test_a_weights_file_path_with_a_space_is_refused():
    """A file is one ``<path> <size> <sha256>`` line in the generated module: a space in its
    path would split it wrongly, so the render stops instead."""
    text = manifest_text().replace('path = "tokenizer.json"', 'path = "my tokenizer.json"', 1)
    assert text != manifest_text()
    with pytest.raises(ManifestError, match="holds a space"):
        PinsRenderer().render(Manifest.parse(text))
