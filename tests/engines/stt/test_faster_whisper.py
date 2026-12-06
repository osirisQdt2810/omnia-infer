"""``FasterWhisperEngine.launch()``'s own model-cache folder must agree with where a prepare
and fetch actually puts the weights (``HomeLayout.model_dir("stt", id)``) — the bug this
regression test is for: ``launch()`` once hardcoded ``"whisper"``, a folder nothing ever wrote
into."""

from __future__ import annotations

from omnia_infer.config.sections.served_model import ServedModel
from omnia_infer.devices.device import Device
from omnia_infer.engines.stt.faster_whisper import FasterWhisperEngine
from omnia_infer.install.env.engine_env import EngineEnv


def test_the_model_dir_matches_where_a_fetch_puts_the_weights(tmp_path):
    env = EngineEnv(tmp_path / "engines" / "faster_whisper" / "env", tmp_path / "models")
    model = ServedModel(id="whisper-small.en", kind="stt", mode="cpu",
                        options={"model": "whisper-small.en"})
    device = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)

    launch = FasterWhisperEngine().launch(model, device, env, 8123)

    model_dir_arg = launch.argv[launch.argv.index("--model-dir") + 1]
    assert model_dir_arg == str(tmp_path / "models" / "stt" / "whisper-small.en")
