"""``ControlService.stop``: ``device`` means ``cpu``/``gpu`` (``ModelManager.stop_all``'s own
rule) — anything else is refused before any model is touched."""

from __future__ import annotations

import pytest

from omnia_infer.core.errors import BadRequest
from omnia_infer.server.services.admin.control import ControlService
from omnia_infer.server.services.jobs import JobBoard


class _PoisonModelManager:
    async def stop_all(self, *args, **kwargs):
        raise AssertionError("an invalid device must never reach the model manager")


@pytest.mark.parametrize("device", ["nvidia", "apple", "", "GPU", "all"])
async def test_an_invalid_device_is_refused(device):
    control = ControlService(_PoisonModelManager(), JobBoard(), "0.6.0")

    with pytest.raises(BadRequest):
        await control.stop(device)


@pytest.mark.parametrize("device", [None, "cpu", "gpu"])
async def test_a_valid_device_reaches_the_model_manager(device):
    calls = []

    class RecordingModelManager:
        async def stop_all(self, reason, *, device=None):
            calls.append(device)
            return []

    control = ControlService(RecordingModelManager(), JobBoard(), "0.6.0")

    await control.stop(device)

    assert calls == [device]
