"""``FasterWhisperEngine.launch()``'s own model-cache folder must agree with where a prepare
and fetch actually puts the weights (``HomeLayout.model_dir("stt", id)``) — the bug this
regression test is for: ``launch()`` once hardcoded ``"whisper"``, a folder nothing ever wrote
into."""

from __future__ import annotations

from omnia_infer.devices.probe import Device
from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
from omnia_infer.inference.engines.stt.faster_whisper import FasterWhisperEngine


def test_the_model_dir_matches_where_a_fetch_puts_the_weights(tmp_path):
    env = EngineEnv(tmp_path / "engines" / "faster_whisper" / "env", tmp_path / "models")
    model = ServedModel(id="whisper-small.en", kind="stt", mode="cpu",
                        options={"model": "whisper-small.en"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    launch = FasterWhisperEngine().launch(model, device, env, 8123)

    model_dir_arg = launch.argv[launch.argv.index("--model-dir") + 1]
    assert model_dir_arg == str(tmp_path / "models" / "stt" / "whisper-small.en")


def test_the_full_argv_is_unchanged_and_names_no_engine(tmp_path):
    """The speech worker's ``--engine`` defaults to faster_whisper: this engine's argv carries
    none, byte for byte what 0.19 launched."""
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="whisper-medium", kind="stt", mode="cpu",
                        options={"model": "whisper-medium"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    launch = FasterWhisperEngine().launch(model, device, env, 8123)

    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.workers.stt", "--model-dir",
        str(tmp_path / "models" / "stt" / "whisper-medium"), "--model-id", "whisper-medium",
        "--device", "cpu", "--compute-type", "int8", "--host", "127.0.0.1", "--port", "8123",
        "--cpu-threads", "0", "--beam-size", "5")
    assert "--engine" not in launch.argv
