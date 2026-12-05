"""GPU mode's answer from every probe's, and where each kind of model runs."""

from __future__ import annotations

from omnia_infer.devices import DeviceProbe, Reason, Support
from omnia_infer.managed import ModeSupport


def _probe(name):
    return type(f"Fake{name.title()}", (DeviceProbe,), {"registry_name": name})


def test_an_nvidia_gpu_that_cannot_run_is_the_answer_not_vulkan_in_its_place():
    old = Support.refused(Reason.DRIVER_TOO_OLD, "driver too old")
    answers = [(_probe("nvidia"), old), (_probe("vulkan"), Support.ready("vulkan"))]
    assert ModeSupport.gpu(answers) is old


def test_the_first_supported_answer_wins_and_none_found_is_no_gpu():
    assert ModeSupport.gpu([(_probe("rocm"), Support.absent()),
                            (_probe("vulkan"), Support.ready("vulkan"))]).backend == "vulkan"
    assert not ModeSupport.gpu([(_probe("rocm"), Support.absent())]).found


def test_speech_runs_on_the_gpu_only_through_cuda():
    assert ModeSupport.runs_on("faster_whisper", "gpu", Support.ready("metal")) == "cpu"
    assert ModeSupport.runs_on("faster_whisper", "gpu", Support.ready("cuda")) == "gpu"
    assert ModeSupport.runs_on("llamacpp", "cpu", Support.ready("cuda")) == "cpu"
