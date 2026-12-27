"""``FasterWhisperEngine.launch()``'s own model-cache folder must agree with where a prepare
and fetch actually puts the weights (``HomeLayout.model_dir("stt", id)``) — the bug this
regression test is for: ``launch()`` once hardcoded ``"whisper"``, a folder nothing ever wrote
into."""

from __future__ import annotations

from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.engines.stt.backends.faster_whisper.engine import FasterWhisperEngine


def test_the_model_dir_matches_where_a_fetch_puts_the_weights(tmp_path):
    env = EngineEnv(tmp_path / "engines" / "faster_whisper" / "env", tmp_path / "models")
    model = ServedModel(id="whisper-small.en", kind="stt", mode="cpu",
                        options={"model": "whisper-small.en"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    launch = FasterWhisperEngine().launch(model, device, env, 8123)

    model_dir_arg = launch.argv[launch.argv.index("--model-dir") + 1]
    assert model_dir_arg == str(tmp_path / "models" / "stt" / "whisper-small.en")


def test_the_full_argv_names_its_recogniser(tmp_path):
    """The speech worker's template (D45): the recogniser this engine names, then its own
    flags."""
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="whisper-medium", kind="stt", mode="cpu",
                        options={"model": "whisper-medium"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    launch = FasterWhisperEngine().launch(model, device, env, 8123)

    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine", "faster_whisper",
        "--model-dir", str(tmp_path / "models" / "stt" / "whisper-medium"),
        "--model-id", "whisper-medium", "--host", "127.0.0.1", "--port", "8123",
        "--streaming", "auto",
        "--device", "cpu", "--compute-type", "int8", "--cpu-threads", "0", "--beam-size", "5")


def test_a_model_s_additional_config_goes_to_the_worker_as_json(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="whisper-medium", kind="stt", mode="cpu",
                        options={"model": "whisper-medium"},
                        additional_config={"stt.faster_whisper": {"b": 2, "a": 1}})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    argv = FasterWhisperEngine().launch(model, device, env, 8123).argv

    assert argv[argv.index("--additional-config") + 1] == '{"stt.faster_whisper":{"a":1,"b":2}}'
    assert argv.index("--additional-config") < argv.index("--device")


def test_a_forced_language_goes_to_the_worker(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="distil-whisper-large-v3", kind="stt", mode="cpu",
                        options={"model": "distil-whisper-large-v3", "language": "en"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    argv = FasterWhisperEngine().launch(model, device, env, 8123).argv

    assert argv[-2:] == ("--language", "en")
