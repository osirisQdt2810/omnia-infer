"""vLLM's ``--gpu-memory-utilization``: never more than the chosen device has free right now.

The catalog's 0.9 asks a 24 GiB card for ~21 GiB; on a shared card with ~14.6 GiB free, vLLM
refused to start. The share is now derived at launch from the device the placement probe chose,
and a device without the room the model needs is refused before vLLM is ever started.
"""

from __future__ import annotations

import pytest

from omnia_infer.inference.engines.launch import EngineEnv, InsufficientMemory, ServedModel
from omnia_infer.inference.engines.text.vllm import MARGIN_MIB, VllmEngine
from tests.helpers import fake_probe, gpu

TOTAL = 24564


def _model(required_mib=15000, **options):
    return ServedModel(id="qwen", kind="text", mode="gpu", required_mib=required_mib,
                       options={"model": "/weights/qwen", **options})


def _picked(used_mib):
    """The device a real placement would hand the engine: the probe's own pick."""
    probe = fake_probe([gpu(3, used=used_mib, total=TOTAL)])
    probe.exclusive = True
    return probe.pick(0)


def _utilization(launch) -> float:
    argv = list(launch.argv)
    return float(argv[argv.index("--gpu-memory-utilization") + 1])


def _launch(tmp_path, model, device):
    return VllmEngine().launch(model, device, EngineEnv(tmp_path / "env", tmp_path / "m"), 9000)


def test_a_card_with_room_keeps_the_configured_share(tmp_path):
    assert _utilization(_launch(tmp_path, _model(), _picked(used_mib=10))) == 0.9


def test_a_shared_card_gets_what_it_has_free_less_the_margin(tmp_path):
    free = 14950  # ~14.6 GiB free: 0.9 of the card (~21.6 GiB) would never start
    device = _picked(used_mib=TOTAL - free)
    utilization = _utilization(_launch(tmp_path, _model(required_mib=12000), device))

    assert utilization < 0.9
    assert utilization * TOTAL <= free - MARGIN_MIB
    assert utilization * TOTAL > free - MARGIN_MIB - TOTAL / 1000  # rounded down, not lost


def test_a_lower_configured_share_is_kept(tmp_path):
    model = _model(required_mib=1000, gpu_memory_utilization=0.3)
    assert _utilization(_launch(tmp_path, model, _picked(used_mib=TOTAL - 14950))) == 0.3


def test_too_little_free_for_the_models_own_need_is_refused_before_starting(tmp_path):
    device = _picked(used_mib=TOTAL - 15500)  # 15500 free: room by placement, not with margin
    with pytest.raises(InsufficientMemory, match="needs 15000 MiB") as raised:
        _launch(tmp_path, _model(required_mib=15000), device)
    assert raised.value.reason_code == "insufficient_memory"


def test_a_device_whose_memory_is_unknown_keeps_the_configured_share(tmp_path):
    device = gpu(0, used=0, total=0, backend="vulkan")
    assert _utilization(_launch(tmp_path, _model(), device)) == 0.9
