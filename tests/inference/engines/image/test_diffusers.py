"""diffusers' bounded offload: its components wait in system RAM, each moved to the GPU only for
its own step."""

from __future__ import annotations

from omnia_infer.inference.engines.image.diffusers import DiffusersEngine
from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
from tests.helpers import gpu


def test_an_offloaded_model_runs_with_cpu_offload_on(tmp_path):
    engine = DiffusersEngine()
    model = ServedModel(id="sdxl-turbo", kind="image", mode="gpu", required_mib=9000,
                        options={"model": "/weights/sdxl", "cpu_offload": False})
    assert engine.can_offload(model)
    offloaded = engine.offloaded(model, 0.2)
    assert offloaded.required_mib == 7200 and offloaded.options["cpu_offload"] is True
    argv = engine.launch(offloaded, gpu(0), EngineEnv(tmp_path / "env", tmp_path), 8800).argv
    assert "--no-cpu-offload" not in argv
