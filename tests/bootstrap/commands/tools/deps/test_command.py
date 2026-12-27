"""``omnia-infer deps check|impact|show|generate`` (D39): exit codes and JSON lines, over this
repository's own manifest and over a throwaway copy of its layout."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from omnia_infer import cli
from omnia_infer.bootstrap.commands import COMMANDS, DepsCommand
from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer

ROOT = Path(__file__).resolve().parents[5]
MANIFEST = ROOT / Manifest.DEFAULT_PATH


def _lines(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_deps_is_a_registered_command():
    assert DepsCommand in COMMANDS


def test_check_passes_on_this_repository(capsys):
    assert cli.main(["deps", "check", "--manifest", str(MANIFEST)]) == 0

    lines = _lines(capsys)
    assert lines == [{"event": "checked", "entries": len(Manifest.read(MANIFEST).entries()),
                      "findings": 0}]


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """This repository's manifest, generated modules, locks and workflows, copied."""
    generated = PinsRenderer().generated_paths(Manifest.read(MANIFEST))
    for rel in (Manifest.DEFAULT_PATH, *generated, ".github/workflows", "extensions"):
        source, target = ROOT / rel, tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(source, target)
    for lock in (ROOT / "src/omnia_infer/engines").glob("*/backends/*/locks/*.txt"):
        (tmp_path / lock.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lock, tmp_path / lock.relative_to(ROOT))
    for folder in ("tests/engines", "tests/library"):
        shutil.copytree(ROOT / folder, tmp_path / folder,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for rel in ("pyproject.toml", "native/rust/kv-keys/pyproject.toml",
                "src/omnia_infer/core/kv_keys/__init__.py",
                "src/omnia_infer/library/install/env/python_builds.py",
                "src/omnia_infer/gateway/workers/go/__init__.py",
                "src/omnia_infer/library/install/fetch/bundle.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_check_reports_each_finding_and_exits_1(copy, capsys):
    pins = copy / PinsRenderer.ENGINES
    pins.write_text(pins.read_text() + "# edited\n")

    assert cli.main(["deps", "check", "--manifest", str(copy / Manifest.DEFAULT_PATH)]) == 1

    lines = _lines(capsys)
    assert lines[0] == {"event": "finding", "entry": PinsRenderer.ENGINES,
                        "message": "differs from the manifest: run `omnia-infer deps generate` "
                                   "(never edit a generated file by hand)"}
    assert lines[-1]["event"] == "checked" and lines[-1]["findings"] == 1


def test_generate_restores_the_modules_and_refreshes_lock_sha256s(copy, capsys):
    manifest = copy / Manifest.DEFAULT_PATH
    row = Manifest.read(manifest).locks("mlx")[0]
    manifest.write_text(manifest.read_text().replace(row.lock_sha256, "0" * 64))
    (copy / PinsRenderer.TTS).write_text("")

    assert cli.main(["deps", "generate", "--manifest", str(manifest)]) == 0

    assert _lines(capsys) == [{"event": "generated", "written": [PinsRenderer.TTS],
                               "manifest_updated": True}]
    assert Manifest.read(manifest).locks("mlx")[0].lock_sha256 == row.lock_sha256
    assert cli.main(["deps", "check", "--manifest", str(manifest)]) == 0


def test_generate_does_not_import_the_catalog_it_may_have_to_restore(copy, capsys,
                                                                     monkeypatch):
    def unimportable(root):
        raise ModuleNotFoundError("omnia_infer.library.catalog.entries.weights")

    monkeypatch.setattr(DepsCommand, "codebase", staticmethod(unimportable))
    (copy / PinsRenderer.TTS).write_text("")

    assert cli.main(["deps", "generate", "--manifest", str(copy / Manifest.DEFAULT_PATH)]) == 0
    assert _lines(capsys)[0]["written"] == [PinsRenderer.TTS]


def test_impact_of_a_name_as_json(capsys):
    assert cli.main(["deps", "impact", "mlx-lm", "--json", "--manifest", str(MANIFEST)]) == 0

    (line,) = _lines(capsys)
    assert line["event"] == "impact"
    assert line["entries"] == ["lock:mlx/macos-arm64-metal"]
    assert line["engines"] == ["mlx"]
    assert line["full_suite"] is False
    assert line["pytest"][-2:] == ["tests/architecture", "tests/contracts"]


def test_impact_as_text(capsys):
    assert cli.main(["deps", "impact", "llamacpp", "--manifest", str(MANIFEST)]) == 0

    out = capsys.readouterr().out
    assert "engines: llamacpp" in out
    assert "tests/engines/text/backends/llamacpp/test_engine.py" in out


def test_impact_of_an_unknown_name_fails(capsys):
    assert cli.main(["deps", "impact", "left-pad", "--manifest", str(MANIFEST)]) == 1

    assert _lines(capsys)[0]["code"] == "unknown_model"


@pytest.mark.parametrize("argv", [["impact"], ["impact", "mlx", "--changed-from", "HEAD"]])
def test_impact_takes_a_name_or_a_ref(argv, capsys):
    assert cli.main(["deps", *argv, "--manifest", str(MANIFEST)]) == 2

    assert _lines(capsys)[0]["code"] == "usage"


def _git(repo: Path, *argv: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *argv],
                   cwd=repo, check=True, capture_output=True)


def test_impact_changed_from_a_ref(copy, capsys):
    _git(copy, "init", "-q")
    _git(copy, "add", "-A")
    _git(copy, "commit", "-q", "-m", "base")
    manifest = copy / Manifest.DEFAULT_PATH
    manifest.write_text(manifest.read_text().replace("size = 17066377", "size = 17066378"))
    cli.main(["deps", "generate", "--manifest", str(manifest)])
    capsys.readouterr()

    assert cli.main(["deps", "impact", "--changed-from", "HEAD", "--json",
                     "--manifest", str(manifest)]) == 0

    (line,) = _lines(capsys)
    assert line["entries"] == ["binary:llamacpp-macos-arm64"]
    assert line["full_suite"] is False
    (copy / "README.md").write_text("x")
    _git(copy, "add", "README.md")
    cli.main(["deps", "impact", "--changed-from", "HEAD", "--json", "--manifest", str(manifest)])
    assert _lines(capsys)[0]["pytest"] is None


def test_impact_changed_from_an_unknown_ref_fails(copy, capsys):
    _git(copy, "init", "-q")

    assert cli.main(["deps", "impact", "--changed-from", "nope", "--manifest",
                     str(copy / Manifest.DEFAULT_PATH)]) == 1


def test_show_an_entry_and_one_field(capsys):
    assert cli.main(["deps", "show", "tool:uv", "--manifest", str(MANIFEST)]) == 0
    entry = _lines(capsys)[0]
    assert (entry["kind"], entry["ref"], entry["id"]) == ("tool", "tool:uv", "uv")

    assert cli.main(["deps", "show", "uv", "--field", "version", "--manifest",
                     str(MANIFEST)]) == 0
    assert capsys.readouterr().out.strip() == entry["version"]

    assert cli.main(["deps", "show", "uv", "--field", "used_by", "--manifest",
                     str(MANIFEST)]) == 0
    assert json.loads(capsys.readouterr().out) == entry["used_by"]


def test_show_an_unknown_field_is_a_usage_mistake(capsys):
    assert cli.main(["deps", "show", "uv", "--field", "colour", "--manifest",
                     str(MANIFEST)]) == 2


def test_no_manifest_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert cli.main(["deps", "check"]) == 2

    line = _lines(capsys)[0]
    assert line["code"] == "no_manifest"
    assert "from a checkout" in line["message"]


def test_the_codebase_names_every_engine_and_model():
    codebase = DepsCommand.codebase(ROOT)

    assert codebase.engines["llamacpp"] == "omnia_infer.engines.text.backends.llamacpp.engine"
    assert "llamacpp" in codebase.models["qwen3-4b-instruct-2507-q4_k_m"]


def test_generate_restores_a_deleted_module_and_its_folder(copy, capsys):
    tested = "extensions/vllm/src/omnia_ext_vllm/patch/tested.py"
    shutil.rmtree(copy / "extensions/vllm")
    (copy / PinsRenderer.EMBEDDINGS).unlink()

    assert cli.main(["deps", "generate", "--manifest", str(copy / Manifest.DEFAULT_PATH)]) == 0

    assert _lines(capsys)[0]["written"] == [PinsRenderer.EMBEDDINGS, tested]
    assert (copy / tested).read_text() == (ROOT / tested).read_text()
