"""``EspeakDataPath``: espeak-ng truncates a data path past its buffer (159 characters on macOS),
so Kokoro and Piper hand it a short copy of their data instead."""

from __future__ import annotations

import os
import shutil
import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.tts.worker.synthesizers import EspeakDataPath, KokoroWorker, PiperWorker


def _long_data_dir(tmp_path: Path) -> Path:
    """An espeak-ng-data folder as deep as an engine env in a real macOS home (~190 chars, and
    no deeper: Windows refuses a path past 260)."""
    base = tmp_path.resolve()
    tail = Path("site-packages") / "espeakng_loader" / "espeak-ng-data"
    padding = max(1, 190 - len(str(base / tail)) - 2)
    data = base / ("a" * (padding // 2)) / ("b" * (padding - padding // 2)) / tail
    data.mkdir(parents=True)
    (data / "phontab").write_bytes(b"phonemes")
    assert len(str(data)) > 185
    return data


@pytest.fixture
def default_root():
    """The real default root (the user's temp folder); only what the test adds is removed, so
    a worker running on this machine keeps its own link."""
    paths = EspeakDataPath()
    before = set(paths.root.iterdir()) if paths.root.is_dir() else set()
    yield paths
    for added in (set(paths.root.iterdir()) if paths.root.is_dir() else set()) - before:
        if added.is_symlink():
            added.unlink()
        else:
            shutil.rmtree(added, ignore_errors=True)


def test_a_long_data_path_is_handed_over_short_under_the_default_root(tmp_path, default_root):
    data = _long_data_dir(tmp_path)
    short = default_root.short(data)
    assert len(str(short)) < EspeakDataPath.MAX_CHARS
    assert (short / "phontab").read_bytes() == b"phonemes"
    assert short.parent == default_root.root.resolve()
    assert len(str(short.resolve())) < EspeakDataPath.MAX_CHARS  # what phonemizer passes on


def test_a_short_data_path_is_used_as_it_is(tmp_path):
    data = tmp_path / "espeak-ng-data"
    data.mkdir()
    if len(str(data.resolve())) >= EspeakDataPath.MAX_CHARS:
        pytest.skip("this machine's temp folder is itself too deep")
    assert EspeakDataPath(tmp_path / "root").short(data) == data.resolve()


def test_the_copy_is_stable_and_reused(tmp_path):
    data = _long_data_dir(tmp_path)
    paths = EspeakDataPath(tmp_path / "root")
    first = paths.short(data)
    assert paths.short(data) == first
    assert EspeakDataPath(tmp_path / "root").short(data) == first
    assert not first.is_symlink()


def test_a_rebuilt_env_gets_a_fresh_copy(tmp_path):
    data = _long_data_dir(tmp_path)
    paths = EspeakDataPath(tmp_path / "root")
    first = paths.short(data)
    shutil.rmtree(data)
    data.mkdir()
    (data / "phontab").write_bytes(b"newer")
    os.utime(data, ns=(1, 1))
    assert (paths.short(data) / "phontab").read_bytes() == b"newer"
    assert paths.short(data) != first


def test_two_envs_get_two_copies(tmp_path):
    one, two = _long_data_dir(tmp_path / "one"), _long_data_dir(tmp_path / "two")
    paths = EspeakDataPath(tmp_path / "root")
    assert paths.short(one) != paths.short(two)


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt",
                    reason="POSIX: a shared temp folder another user could plant a link in")
def test_a_root_that_is_a_link_is_not_trusted(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = tmp_path / "root"
    root.symlink_to(elsewhere, target_is_directory=True)
    data = _long_data_dir(tmp_path)
    assert EspeakDataPath(root).short(data) == data.resolve()


def test_kokoro_points_phonemizer_at_the_short_path(tmp_path, monkeypatch, default_root):
    data = _long_data_dir(tmp_path)
    seen = []
    wrapper = types.SimpleNamespace(set_data_path=seen.append)
    modules = {
        "espeakng_loader": types.SimpleNamespace(get_data_path=lambda: str(data)),
        "misaki": types.ModuleType("misaki"), "misaki.espeak": types.ModuleType("misaki.espeak"),
        "phonemizer": types.ModuleType("phonemizer"),
        "phonemizer.backend": types.ModuleType("phonemizer.backend"),
        "phonemizer.backend.espeak": types.ModuleType("phonemizer.backend.espeak"),
        "phonemizer.backend.espeak.wrapper": types.SimpleNamespace(EspeakWrapper=wrapper),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    KokoroWorker.shorten_espeak_data()

    assert len(seen) == 1 and len(seen[0]) < EspeakDataPath.MAX_CHARS
    assert (Path(seen[0]) / "phontab").read_bytes() == b"phonemes"


def test_piper_loads_its_voice_with_the_short_path(tmp_path, monkeypatch, default_root):
    data = _long_data_dir(tmp_path)
    loaded = {}

    class FakeVoice:
        @staticmethod
        def load(model_path, **kwargs):
            loaded.update(kwargs, model_path=model_path)
            return FakeVoice()

    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(PiperVoice=FakeVoice))
    monkeypatch.setitem(sys.modules, "piper.phonemize_espeak",
                        types.SimpleNamespace(ESPEAK_DATA_DIR=data))
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"onnx")

    PiperWorker(str(voice)).load()

    assert len(str(loaded["espeak_data_dir"])) < EspeakDataPath.MAX_CHARS
    assert (Path(loaded["espeak_data_dir"]) / "phontab").read_bytes() == b"phonemes"
