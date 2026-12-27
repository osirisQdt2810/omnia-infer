"""``ControlService``: ``status`` says per model and mode where it runs and its offload;
``warm`` loads a model in the mode a request would; ``stop``'s ``device`` means ``cpu``/``gpu``
(``ModelManager.stop_all``'s own rule) — anything else is refused before any model is
touched."""

from __future__ import annotations

import pytest

from omnia_infer.core.errors import BadRequest
from omnia_infer.server.services.admin.control import ControlService
from omnia_infer.server.services.jobs import JobBoard


class _NoWarnings:
    def context_warnings(self):
        return []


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


def test_each_replica_decodes_and_keys_beyond_the_contract_are_dropped():
    from omnia_infer.client.schemas.admin.status import ReplicaStatus

    class OneRow:
        def status(self):
            return [{"model": "q", "kind": "text", "mode": "gpu", "running": True,
                     "device": "nvidia:0", "offload": 0.0, "idle_seconds": 1.0, "in_flight": 1,
                     "replicas": [{"model": "q", "offload": 0.0, "device": "nvidia:0",
                                   "port": 41000, "running": True, "starting": False,
                                   "idle_seconds": 1.0, "uptime_seconds": 9.0, "in_flight": 1,
                                   "argv": ("serve", "--api-key", "***")}]}]

    control = ControlService(OneRow(), _NoWarnings(), JobBoard(), "0.10.0")
    [worker] = control.status(admin=True).workers
    assert worker.replicas == (ReplicaStatus(device="nvidia:0", port=41000, running=True,
                                             in_flight=1, argv=("serve", "--api-key", "***")),)
    [as_use] = control.status().workers
    assert as_use.replicas == (ReplicaStatus(device="nvidia:0", port=41000, running=True,
                                             in_flight=1),)


def test_routes_is_the_table_as_proto3_json():
    from omnia_infer.inference.serving.routing.table.routes import ModelRoutes, RouteTableSnapshot
    from omnia_infer.inference.serving.routing.table.source import RecordedRouteTableSource

    source = RecordedRouteTableSource([RouteTableSnapshot(3, 4, (ModelRoutes("m", "cpu"),))])
    control = ControlService(_PoisonModelManager(), None, JobBoard(), "0.8.0", routes=source)
    assert control.routes() == {"epoch": 3, "version": 4,
                                "models": [{"model": "m", "mode": "MODE_CPU"}]}


def test_status_carries_the_config_warnings_the_server_ignored():
    class Warns:
        def context_warnings(self):
            return ['[context."m"]: MLX does not use ctx_size (set for another engine); ignored']

    class NoRows:
        def status(self):
            return []

    status = ControlService(NoRows(), Warns(), JobBoard(), "1.1.3").status()
    assert status.warnings == (
        '[context."m"]: MLX does not use ctx_size (set for another engine); ignored',)
