"""``LockSelector``: ``(engine, os, arch, accelerator) -> its lock file``."""

from __future__ import annotations

from omnia_infer.install.env.lock_selector import LockSelector


def test_a_checked_in_lock_exists():
    selector = LockSelector()
    assert selector.exists("faster_whisper", "linux", "x86_64", "cpu")
    path = selector.path_for("faster_whisper", "linux", "x86_64", "cpu")
    assert path.name == "linux-x86_64-cpu.txt" and path.parent.name == "faster_whisper"


def test_a_missing_combination_does_not_exist():
    selector = LockSelector()
    assert not selector.exists("faster_whisper", "macos", "arm64", "vulkan")


def test_a_custom_root_is_honoured(tmp_path):
    (tmp_path / "piper").mkdir()
    (tmp_path / "piper" / "linux-x86_64-cpu.txt").write_text("piper-tts\n")
    selector = LockSelector(tmp_path)
    assert selector.exists("piper", "linux", "x86_64", "cpu")
