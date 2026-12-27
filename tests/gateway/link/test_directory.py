"""``LineModels``: a gateway worker resolves a request's model and mode from its route table
when the table proves the answer, else asks the supervisor; a pool the table lists needs no
ensuring. Each of ``InstalledModels.resolve``'s branches, answered or deferred."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.gateway.messages import (
    Ensured,
    Failure,
    Resolved,
)
from omnia_infer.core.contracts.routing.routes import (
    ModelRoutes,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
)
from omnia_infer.core.contracts.routing.source import RecordedRouteTableSource
from omnia_infer.gateway.link.channel import RemoteFailure, SupervisorFailure
from omnia_infer.gateway.link.directory import LineModels

READY = RouteReplica("a#1/1", RouteState.READY)
STARTING = RouteReplica("a#2/1", RouteState.STARTING)


class Channel:
    def __init__(self, resolved: Resolved | None = None, ensured: Ensured | None = None) -> None:
        self.resolved = resolved or Resolved(0, "asked", "gpu")
        self.ensured = ensured or Ensured(0)
        self.resolves: list = []
        self.ensures: list = []

    async def resolve(self, kind, model, mode):
        self.resolves.append((kind, model, mode))
        return self.resolved

    async def ensure(self, model, mode):
        self.ensures.append((model, mode))
        return self.ensured


def _models(*rows: ModelRoutes, channel: Channel = None) -> tuple[LineModels, Channel]:
    channel = channel or Channel()
    table = RecordedRouteTableSource([RouteTableSnapshot(1, 1, tuple(rows))])
    return LineModels(table, channel), channel


def _row(mode: str, *replicas: RouteReplica, kind: str = "text") -> ModelRoutes:
    return ModelRoutes("a", mode, kind, "vllm", 1, replicas=replicas)


@pytest.mark.parametrize("rows, mode, kind, expected", [
    ((_row("gpu"),), "gpu", "text", ModelRef("a", Mode.GPU)),          # a mode, its row
    ((_row("gpu", READY),), "", "text", ModelRef("a", Mode.GPU)),      # running in one mode
    ((_row("cpu", READY), _row("gpu", READY)), "", "text", ModelRef("a", Mode.CPU)),
    ((_row("cpu"), _row("gpu", READY)), "", "", ModelRef("a", Mode.GPU)),  # any kind
], ids=["mode-named", "running", "cpu-first", "any-kind"])
async def test_what_the_table_proves_is_answered_from_it(rows, mode, kind, expected):
    models, channel = _models(*rows)
    assert await models.resolve(kind, "a", Mode(mode) if mode else None) == expected
    assert channel.resolves == []


@pytest.mark.parametrize("rows, model, mode, kind", [
    ((), "a", "", "text"),                                    # not in the table
    ((_row("gpu"),), "a", "", "text"),                        # listed, nothing running
    ((_row("cpu", STARTING), _row("gpu", READY)), "a", "", "text"),  # the CPU may run already
    ((_row("gpu", READY, kind="stt"),), "a", "", "text"),     # another kind: a bad request
    ((_row("gpu"),), "a", "cpu", "text"),                     # not in that mode
    ((_row("gpu", READY),), "", "", "text"),                  # no model named: the first
], ids=["absent", "idle", "cpu-starting", "kind", "other-mode", "unnamed"])
async def test_what_the_table_cannot_prove_is_asked(rows, model, mode, kind):
    models, channel = _models(*rows)
    asked = await models.resolve(kind, model, Mode(mode) if mode else None)
    assert asked == ModelRef("asked", Mode.GPU)
    assert channel.resolves == [(kind, model, mode)]


async def test_the_supervisors_refusal_is_raised_as_it_raised_it():
    refused = Channel(Resolved(0, error=Failure("unknown_model", "'z' is not known", 400,
                                                ())))
    models, _channel = _models(channel=refused)
    with pytest.raises(RemoteFailure) as caught:
        await models.resolve("text", "z", None)
    assert (caught.value.code, caught.value.status) == ("unknown_model", 400)
    failing = Channel(Resolved(0, error=Failure("", "a bug", 500)))
    models, _channel = _models(channel=failing)
    with pytest.raises(SupervisorFailure):
        await models.resolve("text", "z", None)


async def test_a_listed_pool_needs_no_ensuring_any_other_is_ensured():
    models, channel = _models(_row("gpu"))
    await models.ensure(ModelRef("a", Mode.GPU))
    assert channel.ensures == []
    await models.ensure(ModelRef("a", Mode.CPU))
    assert channel.ensures == [("a", "cpu")]
    refusing = Channel(ensured=Ensured(0, Failure("not_configured", "no", 503)))
    models, _channel = _models(channel=refusing)
    with pytest.raises(RemoteFailure):
        await models.ensure(ModelRef("a", Mode.CPU))
