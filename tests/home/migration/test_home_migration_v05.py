"""Migration fixtures from §6's acceptance list: a 0.3 home, a 0.4 home, and 0.5 homes (CPU and
GPU) migrate, serve the same selection, adopt llama.cpp builds without network, and adopt a
gateway env holding faster-whisper."""

from __future__ import annotations

import os
import stat

import pytest

from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.offer import BackendResolver
from omnia_infer.environment import Environment, MemoryModel, Platform
from omnia_infer.home import DevicesStore, HomeLayout, SelectionStore
from omnia_infer.home.migration import HomeMigrationV05, LegacyHome
from omnia_infer.install import InstallRecord, ModelLibrary

_TEXT_MODEL = "qwen3-1.7b-q4_k_m"
_STT_MODEL = "whisper-small.en"


def _env(accelerator: str = "cpu") -> Environment:
    return Environment(Platform("linux", "x86_64", accelerator), MemoryModel("discrete", 16384))


def _fake_llama_build(root, backend: str = "cuda") -> None:
    build_dir = root / "bin" / "llama.cpp" / f"b1234-{backend}"
    build_dir.mkdir(parents=True)
    binary = build_dir / "llama-server"
    binary.write_text("#!/bin/sh\necho fake\n", encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)


def _fake_whisper_weights(root, model_id: str) -> None:
    folder = root / ".model-cache" / "whisper" / model_id
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"x" * 1_000_000)


def _fake_cuda_libs(root) -> None:
    folder = root / "bin" / "cuda-libs" / "cublas-12.8.4.1"
    folder.mkdir(parents=True)
    (folder / "cublas64_12.dll").write_bytes(b"x" * 1000)


def _migrate(tmp_path, *, env=None, patch_faster_whisper=True, monkeypatch=None):
    if patch_faster_whisper:
        monkeypatch.setattr(LegacyHome, "gateway_has_faster_whisper", staticmethod(lambda: True))
    home = HomeLayout(tmp_path)
    home.ensure()
    migration = HomeMigrationV05(home, SelectionStore(home.config_file),
                                 DevicesStore(home.config_file),
                                 InstallRecord(home.install_record_file),
                                 ModelLibrary(home.library_file), ModelCatalog(),
                                 BackendResolver(), "0.6.0")
    return migration.run(env or _env()), home


class Test03Home:
    """``omnia-llm``: plain ``[[models]]``, no ``[managed]`` table at all."""

    def _write(self, tmp_path) -> None:
        (tmp_path / "config.toml").write_text(f"""
[server]
port = 8721

[devices]
probe = "cpu"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001
""", encoding="utf-8")

    def test_it_migrates_and_the_text_model_is_selected_in_cpu_mode(self, tmp_path, monkeypatch):
        self._write(tmp_path)

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch,
                                  patch_faster_whisper=False)

        assert migrated
        assert SelectionStore(home.config_file).read() == {
            "text": {"model": _TEXT_MODEL, "mode": "cpu"}}

    def test_a_hand_config_with_an_auto_probe_is_left_alone(self, tmp_path, monkeypatch):
        """The thing this must never do: mistake a hand-written config.toml for a 0.3 home."""
        (tmp_path / "config.toml").write_text(f"""
[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001
""", encoding="utf-8")

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

        assert not migrated
        assert SelectionStore(home.config_file).read() == {}


class Test04Home:
    """0.4: one ``mode`` in ``[managed]``, bare model ids, no per-model mode."""

    def _write(self, tmp_path) -> None:
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cuda"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
mode = "gpu"
text = "{_TEXT_MODEL}"
stt = ["{_STT_MODEL}"]
""", encoding="utf-8")

    def test_it_migrates_every_model_into_the_04_mode(self, tmp_path, monkeypatch):
        self._write(tmp_path)
        _fake_whisper_weights(tmp_path, _STT_MODEL)

        migrated, home = _migrate(tmp_path, env=_env("cuda"), monkeypatch=monkeypatch)

        assert migrated
        assert SelectionStore(home.config_file).read() == {
            "text": {"model": _TEXT_MODEL, "mode": "gpu"},
            "stt": [{"model": _STT_MODEL, "mode": "gpu"}]}


class Test05HomeCpu:
    """0.5: ``[managed.selection]``, each model with its own mode already."""

    def _write(self, tmp_path) -> None:
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[managed]
shared = false

[managed.selection]
text = {{model = "{_TEXT_MODEL}", mode = "cpu"}}
""", encoding="utf-8")

    def test_the_backup_is_written_once_and_migration_is_idempotent(self, tmp_path, monkeypatch):
        self._write(tmp_path)

        first, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)
        backup = home.root / "config.toml.v05.bak"
        assert first and backup.is_file()

        second, _home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)
        assert not second  # already migrated: nothing ran twice


class Test05HomeGpu:
    """0.5 on a non-CUDA machine: a GPU stt choice is what 0.5 actually ran — the CPU."""

    def _write(self, tmp_path) -> None:
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cuda"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
shared = false

[managed.selection]
text = {{model = "{_TEXT_MODEL}", mode = "gpu"}}
stt = [{{model = "{_STT_MODEL}", mode = "gpu"}}]
""", encoding="utf-8")

    def test_an_stt_gpu_choice_on_a_non_cuda_machine_becomes_cpu(self, tmp_path, monkeypatch):
        self._write(tmp_path)
        _fake_whisper_weights(tmp_path, _STT_MODEL)

        migrated, home = _migrate(tmp_path, env=_env("metal"), monkeypatch=monkeypatch)

        assert migrated
        selection = SelectionStore(home.config_file).read()
        assert selection["text"] == {"model": _TEXT_MODEL, "mode": "gpu"}  # text: unaffected
        assert selection["stt"] == [{"model": _STT_MODEL, "mode": "cpu"}]  # stt: clamped

    def test_an_stt_gpu_choice_on_a_cuda_machine_is_kept(self, tmp_path, monkeypatch):
        self._write(tmp_path)
        _fake_whisper_weights(tmp_path, _STT_MODEL)

        _migrated, home = _migrate(tmp_path, env=_env("cuda"), monkeypatch=monkeypatch)

        assert SelectionStore(home.config_file).read()["stt"] == [
            {"model": _STT_MODEL, "mode": "gpu"}]


class TestAdoption:
    def test_an_existing_llama_cpp_build_is_adopted_with_no_network(self, tmp_path, monkeypatch):
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cuda"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[managed]
shared = false
[managed.selection]
text = {{model = "{_TEXT_MODEL}", mode = "gpu"}}
""", encoding="utf-8")
        _fake_llama_build(tmp_path, backend="cuda")

        migrated, home = _migrate(tmp_path, env=_env("cuda"), monkeypatch=monkeypatch,
                                  patch_faster_whisper=False)

        assert migrated
        adopted = DevicesStore(home.config_file).operator_binaries()
        assert adopted["llamacpp"] == str(tmp_path / "bin" / "llama.cpp" / "b1234-cuda" /
                                          "llama-server")
        record = InstallRecord(home.install_record_file).read()
        assert record["llamacpp"].env == "operator" and "gpu" in record["llamacpp"].modes

    def test_an_existing_gguf_file_is_adopted_with_no_network(self, tmp_path, monkeypatch):
        """0.5's own flat .model-cache/gguf/<file> — the same pinned filename a fetch writes
        today, found and hard-linked into models/text/<id>/<file>, never re-fetched."""
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[managed]
shared = false
[managed.selection]
text = {{model = "{_TEXT_MODEL}", mode = "cpu"}}
""", encoding="utf-8")
        gguf_dir = tmp_path / ".model-cache" / "gguf"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "Qwen3-1.7B-Q4_K_M.gguf").write_bytes(b"x" * 1000)

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

        assert migrated
        new_file = home.model_dir("text", _TEXT_MODEL) / "Qwen3-1.7B-Q4_K_M.gguf"
        old_file = gguf_dir / "Qwen3-1.7B-Q4_K_M.gguf"
        assert new_file.is_file() and os.path.samefile(new_file, old_file)
        library = ModelLibrary(home.library_file).entry(_TEXT_MODEL)
        assert library.weights_present and "cpu" in library.prepared_modes

    def test_a_0_5_paths_model_cache_override_is_honoured(self, tmp_path, monkeypatch):
        """The review's own named NIT: a 0.5 home that moved its weights cache (``[paths]
        model_cache``, e.g. to a bigger drive) must still have them found, not assumed to sit
        at the default ``.model-cache/``."""
        custom_cache = tmp_path / "elsewhere"
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[paths]
model_cache = "{custom_cache.as_posix()}"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001

[managed]
shared = false
[managed.selection]
text = {{model = "{_TEXT_MODEL}", mode = "cpu"}}
""", encoding="utf-8")
        gguf_dir = custom_cache / "gguf"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "Qwen3-1.7B-Q4_K_M.gguf").write_bytes(b"x" * 1000)

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

        assert migrated
        new_file = home.model_dir("text", _TEXT_MODEL) / "Qwen3-1.7B-Q4_K_M.gguf"
        old_file = gguf_dir / "Qwen3-1.7B-Q4_K_M.gguf"
        assert new_file.is_file() and os.path.samefile(new_file, old_file)
        library = ModelLibrary(home.library_file).entry(_TEXT_MODEL)
        assert library.weights_present and "cpu" in library.prepared_modes

    def test_schema_version_is_written_once(self, tmp_path, monkeypatch):
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "{_TEXT_MODEL}"
kind = "text"
engine = "llamacpp"
port = 9001
""", encoding="utf-8")

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

        assert migrated
        assert home.config_file.read_text(encoding="utf-8").startswith("schema_version = 6")

    def test_faster_whisper_beside_the_gateway_is_adopted_with_its_weights(self, tmp_path,
                                                                           monkeypatch):
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
shared = false
[managed.selection]
stt = [{{model = "{_STT_MODEL}", mode = "cpu"}}]
""", encoding="utf-8")
        _fake_whisper_weights(tmp_path, _STT_MODEL)

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch)

        assert migrated
        record = InstallRecord(home.install_record_file).read()
        assert record["faster_whisper"].env == "gateway"
        assert "cpu" in record["faster_whisper"].modes
        library = ModelLibrary(home.library_file).entry(_STT_MODEL)
        assert library.weights_present and "cpu" in library.prepared_modes
        # Adopted in place: the new path has the same bytes, hard-linked, not moved or copied
        # over the network — the old file is still exactly where 0.5 left it.
        new_file = home.model_dir("stt", _STT_MODEL) / "model.bin"
        old_file = tmp_path / ".model-cache" / "whisper" / _STT_MODEL / "model.bin"
        assert new_file.is_file() and old_file.is_file()
        assert os.path.samefile(new_file, old_file)

    def test_a_migrated_cuda_whisper_adopts_0_5s_own_cublas_with_no_network(self, tmp_path,
                                                                            monkeypatch):
        """The review's own named bug: a 0.5 home kept cuBLAS at bin/cuda-libs/<tag>/, which
        0.6's WorkerPoolFactory never looks at (only bin/cuda/<version>/) — an adopted
        faster-whisper's GPU mode launched with no cuBLAS on its library path at all (Windows:
        "cublas64_12.dll not found")."""
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cuda"

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
shared = false
[managed.selection]
stt = [{{model = "{_STT_MODEL}", mode = "gpu"}}]
""", encoding="utf-8")
        _fake_whisper_weights(tmp_path, _STT_MODEL)
        _fake_cuda_libs(tmp_path)

        migrated, home = _migrate(tmp_path, env=_env("cuda"), monkeypatch=monkeypatch)

        assert migrated
        new_file = home.cuda_dir / "12.8" / "cublas64_12.dll"
        old_file = tmp_path / "bin" / "cuda-libs" / "cublas-12.8.4.1" / "cublas64_12.dll"
        assert new_file.is_file() and old_file.is_file()
        assert os.path.samefile(new_file, old_file)

    def test_no_cuda_libs_here_either_is_left_for_prepare(self, tmp_path, monkeypatch):
        """CUDA mode, but 0.5 never actually fetched cuBLAS (e.g. it only ever ran CPU mode
        locally): nothing to adopt, no crash — `prepare` fetches it fresh, as normal."""
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cuda"

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
shared = false
[managed.selection]
stt = [{{model = "{_STT_MODEL}", mode = "gpu"}}]
""", encoding="utf-8")
        _fake_whisper_weights(tmp_path, _STT_MODEL)

        migrated, home = _migrate(tmp_path, env=_env("cuda"), monkeypatch=monkeypatch)

        assert migrated
        assert not home.cuda_dir.exists()

    def test_faster_whisper_not_installed_beside_the_gateway_is_left_for_prepare(self, tmp_path,
                                                                                 monkeypatch):
        (tmp_path / "config.toml").write_text(f"""
[devices]
probe = "cpu"

[[models]]
id = "{_STT_MODEL}"
kind = "stt"
engine = "faster_whisper"
port = 9002

[managed]
shared = false
[managed.selection]
stt = [{{model = "{_STT_MODEL}", mode = "cpu"}}]
""", encoding="utf-8")
        monkeypatch.setattr(LegacyHome, "gateway_has_faster_whisper",
                           staticmethod(lambda: False))

        migrated, home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

        assert migrated
        assert InstallRecord(home.install_record_file).read() == {}


@pytest.mark.parametrize("name", ["bin", ".model-cache"])
def test_a_fresh_06_home_is_never_touched(tmp_path, monkeypatch, name):
    """No config.toml at all: nothing pre-0.6 here, migration is a no-op."""
    (tmp_path / name).mkdir()

    migrated, _home = _migrate(tmp_path, monkeypatch=monkeypatch, patch_faster_whisper=False)

    assert not migrated
