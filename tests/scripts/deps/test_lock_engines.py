"""``scripts/deps/lock_engines.py`` builds one ``uv pip compile`` invocation per ``[[lock]]`` row of
``deploy/deps/manifest.toml`` (D39): every lock's header names its own reproduction command,
never the machine that compiled it (``--custom-compile-command``, a public repo's own concern);
the row's ``exclude_newer`` makes the regeneration reproducible; a lock resolved against an
extra index (vLLM/diffusers/kokoro's CUDA and CPU-torch rows) also records that index in the
lock itself (``--emit-index-url``), or the installer's pip, restricted to the lock file alone,
never sees it and refuses the ``+cu126``/``+cpu`` local version pinned there (0.6.3's own bug)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import LOCK_ENGINES as lock_engines

_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
_SHA = "0" * 64


def _row(**fields):
    defaults = {"engine": "faster_whisper", "target": "linux-x86_64", "python": "3.13",
                "roots": ("av",), "exclude_newer": "2026-12-06T20:16:50Z", "lock_sha256": _SHA}
    return lock_engines.LockRow(**{**defaults, **fields})


def test_every_lock_names_its_own_reproduction_command_not_a_machine_path():
    args = lock_engines.compile_args(_row(), Path("out.txt"))

    assert args[args.index("--custom-compile-command") + 1] == (
        "python -m scripts.deps.lock_engines faster_whisper")
    assert args[args.index("--exclude-newer") + 1] == "2026-12-06T20:16:50Z"
    assert "--emit-index-url" not in args
    assert args[-3:] == ["-o", "out.txt", "-"]


def test_an_extra_index_lock_also_emits_its_index_url():
    args = lock_engines.compile_args(_row(engine="vllm", target="linux-x86_64-cuda",
                                          python="3.12", roots=("torch==2.9.1",),
                                          extra_index=_CUDA_INDEX), Path("out.txt"))

    assert "--emit-index-url" in args
    assert args[args.index("--extra-index-url") + 1] == _CUDA_INDEX
    assert args[args.index("--python-platform") + 1] == "x86_64-manylinux_2_28"


def test_no_emit_packages_are_left_out_one_flag_each():
    args = lock_engines.compile_args(_row(no_emit=("torch", "sympy")), Path("out.txt"))

    assert [args[i + 1] for i, a in enumerate(args) if a == "--no-emit-package"] == [
        "torch", "sympy"]


def test_overrides_go_in_a_file_named_relative_to_a_scratch_folder(monkeypatch, tmp_path):
    """vllm-metal's row (D42): uv writes the override file's path into the lock, so it is
    relative (never a temporary folder's), and the macOS floor reaches uv's environment."""
    captured = {}

    def run(args, **kw):
        captured.update(args=args, env=kw["env"], cwd=kw["cwd"],
                        overrides=(Path(kw["cwd"]) / "overrides.txt").read_text())

    monkeypatch.setattr(lock_engines, "_run", run)
    lock_engines.lock_one(_row(engine="vllm_metal", target="macos-arm64-metal", python="3.12",
                               overrides=("mlx-lm==0.32.2",), macos_target="15.0"), tmp_path)

    args = captured["args"]
    assert args[args.index("--override") + 1] == "overrides.txt"
    assert captured["overrides"] == "mlx-lm==0.32.2\n"
    assert captured["env"]["MACOSX_DEPLOYMENT_TARGET"] == "15.0"
    assert Path(args[args.index("-o") + 1]).is_absolute()


def test_a_row_without_overrides_passes_neither_flag_nor_environment(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(lock_engines, "_run", lambda args, **kw: captured.update(
        args=args, env=kw["env"]))

    lock_engines.lock_one(_row(), tmp_path)

    assert "--override" not in captured["args"] and captured["env"] is None


def test_lock_one_writes_the_row_under_its_package_path(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(lock_engines, "_run", lambda args, **kw: captured.update(
        args=args, input=kw["input"]))

    dest = lock_engines.lock_one(_row(roots=("av", "ctranslate2>=4.7,<5")), tmp_path)

    assert dest == tmp_path / "engines/stt/backends/faster_whisper/locks/linux-x86_64-cpu.txt"
    assert captured["input"] == "av\nctranslate2>=4.7,<5\n"


def test_an_unknown_engine_is_refused():
    with pytest.raises(SystemExit, match="no \\[\\[lock\\]\\] row for 'nope'"):
        lock_engines.main(["nope"])


def test_every_row_targets_a_platform_the_script_knows():
    manifest = lock_engines.Manifest.read(lock_engines.MANIFEST)

    assert {row.target for row in manifest.locks()} <= set(lock_engines._TARGETS)
