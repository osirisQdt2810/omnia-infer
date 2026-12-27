"""``Wav2Vec2OnnxEngine``: the phoneme recogniser on a Mac's CPU (1.2, D46). Its build, its argv
with the G2P switch read at launch, and its weights folder."""

from __future__ import annotations

import types

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.stt.backends.wav2vec2_onnx.engine import Wav2Vec2OnnxEngine

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 16384))
CPU = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def _argv(tmp_path):
    model = ServedModel(id="wav2vec2-phonemes-large", kind="stt", mode="cpu",
                        options={"model": "wav2vec2-phonemes-large"})
    return Wav2Vec2OnnxEngine().launch(model, CPU, EngineEnv(tmp_path / "env",
                                                             tmp_path / "models"), 9100).argv


def test_the_g2p_switch_is_on_the_command_line_and_read_at_each_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_G2P", raising=False)
    argv = _argv(tmp_path)
    assert argv[argv.index("--engine") + 1] == "wav2vec2_onnx"
    assert argv[argv.index("--g2p") + 1] == "auto"
    assert argv[argv.index("--model-dir") + 1] == str(
        tmp_path / "models" / "stt" / "wav2vec2-phonemes-large")

    monkeypatch.setenv("OMNIA_INFER_G2P", " CMUdict ")
    assert _argv(tmp_path)[_argv(tmp_path).index("--g2p") + 1] == "cmudict"
    monkeypatch.setenv("OMNIA_INFER_G2P", "gruut")
    assert _argv(tmp_path)[_argv(tmp_path).index("--g2p") + 1] == "auto"


def test_cpu_on_a_mac_only_and_no_word_timestamps():
    engine = Wav2Vec2OnnxEngine()
    assert engine.support(Mode.CPU, MAC).supported
    assert engine.support(Mode.CPU, LINUX).reason_code == "no_build"
    assert engine.support(Mode.GPU, MAC).reason_code == "no_build"
    assert not engine.word_timestamps


def test_the_weights_are_the_model_s_own_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="config.json"),))
    assert Wav2Vec2OnnxEngine().weights_options(tmp_path / "wav2vec2-phonemes-base", variant) \
        == {"model": "wav2vec2-phonemes-base"}
