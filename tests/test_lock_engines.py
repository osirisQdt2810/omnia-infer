"""``scripts/lock_engines.py`` builds one ``uv pip compile`` invocation per lock (``lock_one``):
every lock's header now names its own reproduction command, never the machine that compiled it
(``--custom-compile-command``, a public repo's own concern); a lock resolved against an extra
index (vLLM/diffusers/kokoro's CUDA and CPU-torch rows) also records that index in the lock
itself (``--emit-index-url``), or the installer's pip, restricted to the lock file alone, never
sees it and refuses the ``+cu126``/``+cpu`` local version pinned there (0.6.3's own bug)."""

from __future__ import annotations

from tests.helpers import LOCK_ENGINES as lock_engines


def _built_args(monkeypatch, engine, key, python_version, requirements, extra_index):
    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args

    monkeypatch.setattr(lock_engines, "_run", fake_run)
    lock_engines.lock_one(engine, key, python_version, requirements, extra_index)
    return captured["args"]


def test_every_lock_names_its_own_reproduction_command_not_a_machine_path(monkeypatch):
    args = _built_args(monkeypatch, "faster_whisper", "linux-x86_64", "3.13", ("av",), None)

    assert "--custom-compile-command" in args
    assert args[args.index("--custom-compile-command") + 1] == (
        "python scripts/lock_engines.py faster_whisper")
    assert "--emit-index-url" not in args


def test_an_extra_index_lock_also_emits_its_index_url(monkeypatch):
    args = _built_args(monkeypatch, "vllm", "linux-x86_64-cuda", "3.12",
                      ("torch==2.9.1", "vllm==0.16.0"), lock_engines._CUDA_INDEX)

    assert "--emit-index-url" in args
    assert "--extra-index-url" in args
    assert args[args.index("--extra-index-url") + 1] == lock_engines._CUDA_INDEX
    assert "--custom-compile-command" in args
    assert args[args.index("--custom-compile-command") + 1] == (
        "python scripts/lock_engines.py vllm")
