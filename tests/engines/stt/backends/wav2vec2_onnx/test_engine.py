"""``Wav2Vec2OnnxEngine``: the recogniser of sounds on a Mac's CPU (1.2, D46). Its build, and the
G2P switch read at launch."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.stt.backends.wav2vec2_onnx.engine import Wav2Vec2OnnxEngine
from tests.engines.launches import told

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 16384))
CPU = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def _setup(tmp_path):
    model = ServedModel(id="wav2vec2-phonemes-large", kind="stt", mode="cpu",
                        options={"model": "wav2vec2-phonemes-large"})
    return told(Wav2Vec2OnnxEngine().launch(
        model, CPU, EngineEnv(tmp_path / "env", tmp_path / "models"), 9100))[1]


def test_the_g2p_switch_is_told_and_read_at_each_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_G2P", raising=False)
    assert _setup(tmp_path)["g2p"] == "auto"
    monkeypatch.setenv("OMNIA_INFER_G2P", " CMUdict ")
    assert _setup(tmp_path)["g2p"] == "cmudict"
    monkeypatch.setenv("OMNIA_INFER_G2P", "gruut")
    assert _setup(tmp_path)["g2p"] == "auto"


def test_it_runs_on_a_mac_s_processor_only():
    engine = Wav2Vec2OnnxEngine()
    assert engine.support(Mode.CPU, MAC).supported
    assert engine.support(Mode.CPU, LINUX).reason_code == "no_build"
    assert engine.support(Mode.GPU, MAC).reason_code == "no_build"
