"""``ControlService``: ``status`` says per model and mode where it runs and its offload;
``warm`` loads a model in the mode a request would; ``stop``'s ``device`` means ``cpu``/``gpu``
(``ModelManager.stop_all``'s own rule) — anything else is refused before any model is
touched."""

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
    control = ControlService(_PoisonModelManager(), None, JobBoard(), "0.8.0")

    with pytest.raises(BadRequest):
        await control.stop(device)


@pytest.mark.parametrize("device", [None, "cpu", "gpu"])
async def test_a_valid_device_reaches_the_model_manager(device):
    calls = []

    class RecordingModelManager:
        async def stop_all(self, reason, *, device=None):
            calls.append(device)
            return []

    control = ControlService(RecordingModelManager(), None, JobBoard(), "0.8.0")

    await control.stop(device)

    assert calls == [device]


async def test_status_and_warm_say_where_each_model_runs(tmp_path, monkeypatch):
    from omnia_infer.client.schemas.values import Mode, ModelRef
    from tests.helpers import FakeWorkers
    from tests.server.services.test_installed_models import QWEN, _installed

    FakeWorkers(monkeypatch)
    installed, manager, _factory = _installed(tmp_path)
    control = ControlService(manager, installed, JobBoard(), "0.8.0")

    assert await control.warm([QWEN, "no-such-model"]) == [QWEN, "no-such-model"]

    status = control.status()
    assert status.api == "0.8"
    [worker] = status.workers
    assert (worker.model, worker.kind, worker.mode, worker.running) == (QWEN, "text", "gpu",
                                                                         True)
    assert (worker.device, worker.offload) == ("nvidia:0", 0.0)
    assert manager.registered(ModelRef(QWEN, Mode.GPU))
