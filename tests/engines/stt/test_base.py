"""``SpeechToTextEngine``: what is the same for all of its engines: where a model's weights are, and
what its worker is told."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.registry import ENGINES
from tests.engines.launches import told

ENV = EngineEnv(Path("/h/env"), Path("/h/models"))
CPU = Device("cpu", 0, "CPU", 0)
SPEECH = sorted(name for name, engine in ENGINES.items() if engine.kind.value == "stt")


def _launch(name, additional_config=None, **options):
    model = ServedModel(id="mine", kind="stt", mode="cpu", options={"model": "mine/w", **options},
                        additional_config=additional_config or {})
    return ENGINES.get(name)().launch(model, CPU, ENV, 9000)


@pytest.mark.parametrize("name", SPEECH)
def test_the_weights_are_where_a_fetch_puts_them_or_where_a_person_says(name):
    assert told(_launch(name))[0] == Path("/h/models/stt/mine/w")
    assert told(_launch(name, model=str(Path("/disk/w").absolute())))[0] == \
        Path("/disk/w").absolute()
    with pytest.raises(ConfigError, match="no model to serve"):
        _launch(name, model="")
    with pytest.raises(ConfigError, match="model"):
        ENGINES.get(name)().check_options(ServedModel(id="x", kind="stt", mode="cpu"))


@pytest.mark.parametrize("name, path, folder", [
    ("faster_whisper", "model.bin", "mine"), ("mlx_whisper", "mlx/config.json", "mine/mlx"),
    ("nemo", "nemo/m.nemo", "mine/nemo"), ("parakeet_mlx", "mlx/config.json", "mine/mlx"),
    ("sherpa_onnx", "onnx/tokens.txt", "mine/onnx"),
    ("tinyasr", "models/en.tzf.gz", "mine/models"), ("wav2vec2_onnx", "onnx/model.onnx", "mine")])
def test_a_variant_s_files_have_a_folder_of_their_own(name, path, folder):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path=path),))
    engine, weights = ENGINES.get(name)(), Path("/h/models/stt/mine")
    assert engine.catalog_options(variant, Mode.CPU, weights) == {"model": folder}
    variant.assets = ()
    assert engine.catalog_options(variant, Mode.CPU, weights) == {"model": "mine"}


@pytest.mark.parametrize("name", SPEECH)
def test_the_worker_is_told_the_language_and_the_live_decoder(name, monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_STT_STREAMING", raising=False)
    settings = told(_launch(name))[1]
    assert settings["streaming"] == "auto" and not {"language", "model"} & settings.keys()
    monkeypatch.setenv("OMNIA_INFER_STT_STREAMING", "redecode")
    settings = told(_launch(name, language="en"))[1]
    assert (settings["streaming"], settings["language"]) == ("redecode", "en")


@pytest.mark.parametrize("name", SPEECH)
def test_of_the_model_s_tables_it_is_told_its_own_engine_s(name):
    tables = {f"stt.{name}": {"known": [70, 1]}, "stt.another": {"unknown": 1}}
    settings = told(_launch(name, tables))[1]
    assert settings["known"] == [70, 1] and "unknown" not in settings
