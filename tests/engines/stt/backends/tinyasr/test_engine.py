"""``TinyAsrEngine``: what its worker is told, and where it runs."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.stt.backends.tinyasr.engine import TinyAsrEngine
from omnia_infer.library.catalog.models import ModelCatalog
from tests.engines.launches import told

LOCKS = Path(inspect.getfile(TinyAsrEngine)).with_name("locks")
CPU = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def _model(**options) -> ServedModel:
    return ServedModel(id="tinyasr-en-es-it-pt", kind="stt", mode="cpu", options=options)


def test_its_worker_is_told_its_folder_threads_and_language(tmp_path):
    (variant,) = ModelCatalog().get("tinyasr-en-es-it-pt").variants
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    options = TinyAsrEngine().catalog_options(variant, Mode.CPU, env.model_cache / "stt" /
                                              "tinyasr-en-es-it-pt")

    folder, settings = told(TinyAsrEngine().launch(
        _model(**options, cpu_threads=2, language="es"), CPU, env, 9000))

    assert folder == env.model_cache / "stt" / "tinyasr-en-es-it-pt" / "models"
    assert (settings["cpu_threads"], settings["language"]) == (2, "es")


def test_a_negative_thread_count_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cpu_threads"):
        TinyAsrEngine().launch(_model(model="m", cpu_threads=-1), CPU,
                               EngineEnv(tmp_path / "e", tmp_path / "m"), 1)


def test_it_has_a_build_only_where_a_lock_pins_its_published_wheel():
    """No build is offered that ``Prepare`` could not install."""
    locks = {path.name for path in LOCKS.glob("*.txt")}

    assert {f"{build.pattern.os}-{build.pattern.arch}-{build.mode.value}.txt"
            for build in TinyAsrEngine.builds} == locks
    for name in locks:
        assert "/releases/download/tinyasr-v" in (LOCKS / name).read_text(encoding="utf-8")
