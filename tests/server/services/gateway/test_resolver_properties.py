"""``TableResolver``'s property over seeded random states (500 cases): over the table the
coordinator publishes for its own pools, the worker's answer is never different from what one
process's ``ModelResolver`` answers; it only asks where the table proves nothing."""

from __future__ import annotations

import asyncio
import random

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.routing.table.source import RecordedRouteTableSource
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.services.gateway.resolver import TableResolver
from omnia_infer.server.services.inference import ModelResolver

CASES = 500


class _Running:
    pid = 0

    def poll(self):
        return None


def _seed(container: Container, rng: random.Random, models: list[tuple[str, str]],
          logs) -> None:
    """Every model's pools as a random state: unregistered, idle, starting, loading or
    running, in each mode."""
    manager = container.model_manager
    loop = asyncio.get_event_loop()
    for model, kind in models:
        manager.unregister_all(model)
        for mode in Mode:
            state = rng.choice(("none", "idle", "starting", "loading", "running"))
            if state == "none":
                continue
            pool = WorkerPool(model, 0, logs, launch_factory=lambda port, device, offload: None)
            if state != "idle":
                worker, _queue = pool._new_replica()
                if state in ("loading", "running"):
                    worker._group = _Running()
                if state in ("starting", "loading"):
                    worker._start = loop.create_future()
            manager.register(ModelRef(model, mode), kind, pool, "cpu", "fake")


async def test_the_table_never_answers_otherwise_than_one_process(tmp_path):
    container = Container(tmp_path)
    resolver = ModelResolver(container.installed_models)
    catalog = [(s.id, s.kind.value) for s in container.catalog.models()]
    rng = random.Random(27)
    models = rng.sample(catalog, 4)
    answered = 0
    for _case in range(CASES):
        _seed(container, rng, models, tmp_path)
        table = RecordedRouteTableSource([container.model_manager.routes.current()])
        worker = TableResolver(table, channel=None)
        for model, kind in models + [("no-such-model", "text")]:
            for asked_kind in ("", kind, "stt" if kind != "stt" else "text"):
                for mode in (None, Mode.CPU, Mode.GPU):
                    ours = worker.from_table(asked_kind, model, mode)
                    if ours is None:
                        continue
                    answered += 1
                    assert ours == resolver.named(asked_kind, model, mode)
    assert answered > CASES  # it answers often: the property is not vacuous
