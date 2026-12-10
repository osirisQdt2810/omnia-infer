"""``AgentDirectory`` with nodes: a node registers under its own name only, with a secure proxy,
the same minor version and platform; a call from another credential is told to register again;
a node's lease and beat are its own; epochs start at a random base; each epoch has its own data
token; an expiry with the token gone is ``revoked``; and the node metrics exist only with nodes."""

from __future__ import annotations

import pytest

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.agents import ReplicaReport, ReplicaState
from omnia_infer.inference.agents.coordinator import (
    AgentDirectory,
    AgentMetrics,
    AgentRefused,
    NodeTerms,
)
from omnia_infer.inference.agents.messages import DeviceReport, SliceReport
from omnia_infer.inference.agents.protocol import CommandPoll, Registration, Report, Snapshot
from tests.helpers import gpu

TERMS = NodeTerms("0.14", "linux/cuda", ("nvidia", "cpu"))
URL = "https://gpu-b.example:8724"


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _registration(agent_id="gpu-b", *, version="0.14.1", platform="linux/cuda", url=URL,
                  slices=("nvidia",), running=()):
    devices = (DeviceReport(gpu(0), gpu(0).eligibility(True)),)
    return Registration(agent_id, version, 1, Snapshot(
        tuple(SliceReport(name, devices) for name in slices), tuple(running)), url, platform)


def _directory(**kwargs):
    clock = Clock()
    directory = AgentDirectory(clock=clock, terms=TERMS, node_lease_seconds=2.0,
                               poll_seconds=0.01, **kwargs)
    lost = []
    directory.on_lost(lost.append)
    return directory, clock, lost


def test_a_node_registers_under_its_name_with_its_own_lease_and_a_data_token():
    directory, _clock, _lost = _directory()
    lease = directory.register(_registration(), node="gpu-b")
    assert (lease.lease_seconds, lease.heartbeat_seconds) == (2.0, 0.4)
    assert len(lease.data_token) >= 32 and "data_token" not in repr(lease)
    session = directory.session("gpu-b")
    assert (session.node, session.data_url, session.data_token) == ("gpu-b", URL,
                                                                    lease.data_token)
    assert directory.nodes() == (session,)
    local = directory.register(Registration("cpu"))
    assert (local.lease_seconds, local.heartbeat_seconds, local.data_token) == (5.0, 1.0, "")


def test_each_epoch_has_its_own_data_token():
    directory, _clock, lost = _directory()
    first = directory.register(_registration(), node="gpu-b")
    second = directory.register(_registration(), node="gpu-b")
    assert second.epoch == first.epoch + 1 and second.data_token != first.data_token
    assert lost == ["gpu-b"]


@pytest.mark.parametrize("registration, why", [
    (_registration("gpu-c"), "cannot register as"),
    (_registration(version="0.13.1"), "agent version 0.13.1"),
    (_registration(platform="windows/cuda"), "platform windows/cuda"),
    (_registration(url=""), "https data_url"),
    (_registration(url="http://gpu-b.example:8724"), "https data_url"),
])
def test_a_node_against_the_terms_is_refused(registration, why):
    directory, _clock, _lost = _directory()
    with pytest.raises(AgentRefused, match=why):
        directory.register(registration, node="gpu-b")
    assert directory.session(registration.agent_id) is None


def test_plain_http_to_loopback_is_allowed_and_a_local_id_is_not_taken():
    directory, _clock, _lost = _directory()
    directory.register(_registration(url="http://127.0.0.1:9001"), node="gpu-b")
    directory.register(Registration("cpu"))
    with pytest.raises(AgentRefused, match="taken"):
        directory.register(_registration("cpu", url="http://127.0.0.1:9002"), node="cpu")


def test_a_slice_outside_the_terms_is_said_and_never_offered(caplog):
    directory, _clock, _lost = _directory()
    lease = directory.register(_registration(slices=("nvidia", "rocm")), node="gpu-b")
    assert "offers rocm, not in [nodes] slices" in caplog.text
    session = directory.session("gpu-b")
    assert session.devices("rocm") == () and session.devices("nvidia")
    directory.report(Report("gpu-b", lease.epoch, snapshot=_registration(
        slices=("rocm", "nvidia")).snapshot), node="gpu-b")
    assert session.devices("rocm") == () and session.devices("nvidia")
    local = directory.register(Registration("cpu", snapshot=_registration(
        slices=("rocm",)).snapshot))
    assert local.epoch and directory.session("cpu").devices("rocm")


async def test_a_call_from_another_credential_registers_again():
    directory, _clock, _lost = _directory()
    lease = directory.register(_registration(), node="gpu-b")
    assert directory.report(Report("gpu-b", lease.epoch), node="gpu-b").reregister is False
    assert directory.report(Report("gpu-b", lease.epoch), node="gpu-c").reregister is True
    assert directory.report(Report("gpu-b", lease.epoch)).reregister is True
    batch = await directory.commands(CommandPoll("gpu-b", lease.epoch), node="gpu-c")
    assert batch.reregister is True
    assert (await directory.commands(CommandPoll("gpu-b", lease.epoch), node="gpu-b")) \
        .reregister is False


def test_a_nodes_lease_runs_on_its_own_length_and_a_revoked_token_says_so():
    issued = {"gpu-b", "gpu-c"}
    directory, clock, lost = _directory(issued=issued.__contains__)
    metrics = AgentMetrics(MetricRegistry(), directory.counts, nodes=directory.node_rows,
                           node_names=lambda: sorted(issued))
    directory.metrics = metrics
    directory.register(_registration(), node="gpu-b")
    directory.register(_registration("gpu-c"), node="gpu-c")
    directory.register(Registration("cpu"))
    clock.now += 2.5
    issued.discard("gpu-c")
    directory.expire()
    assert sorted(lost) == ["gpu-b", "gpu-c"] and not directory.session("cpu").lost
    assert directory.session("gpu-b").lost_reason == "lease"
    assert directory.session("gpu-c").lost_reason == "revoked"


def test_epochs_start_at_a_random_base_unless_told():
    bases = {AgentDirectory().register(Registration("cpu")).epoch for _ in range(5)}
    assert len(bases) == 5 and all(1 <= b <= 2 ** 30 for b in bases)
    assert AgentDirectory(epoch_start=7).register(Registration("cpu")).epoch == 7


def test_the_node_families_render_only_with_nodes():
    registry = MetricRegistry()
    directory, clock, _lost = _directory()
    directory.metrics = AgentMetrics(registry, directory.counts, agents=("cpu",))
    directory.register(_registration(), node="gpu-b")
    assert "omnia_infer_node_" not in registry.render()

    registry = MetricRegistry()
    running = ReplicaReport("m#1", "m", ReplicaState.READY, gpu(0), generation=1)
    directory, clock, _lost = _directory()
    directory.metrics = AgentMetrics(registry, directory.counts, nodes=directory.node_rows,
                                     node_names=lambda: ["gpu-b"])
    lease = directory.register(_registration(), node="gpu-b")
    clock.now += 1.5
    directory.report(Report("gpu-b", lease.epoch, snapshot=Snapshot(replicas=(running,))),
                     node="gpu-b")
    clock.now += 0.5
    directory.lose("gpu-b", "unreachable")
    directory.register(_registration("gpu-c"), node="gpu-c")
    directory.lose("gpu-c", "lease")
    text = registry.render()
    assert 'omnia_infer_node_up{node="gpu-b"} 0.0' in text
    assert 'omnia_infer_node_report_age_seconds{node="gpu-b"} 0.5' in text
    assert 'omnia_infer_node_replicas{node="gpu-b"} 1.0' in text
    assert 'omnia_infer_agent_losses_total{agent="gpu-b",reason="unreachable"} 1.0' in text
    assert 'omnia_infer_agent_losses_total{agent="other",reason="lease"} 1.0' in text


def test_an_older_epochs_failure_never_loses_a_newer_session():
    directory, _clock, lost = _directory()
    old = directory.register(_registration(), node="gpu-b")
    new = directory.register(_registration(), node="gpu-b")
    lost.clear()
    directory.lose("gpu-b", "unreachable", epoch=old.epoch)
    assert not directory.session("gpu-b").lost and lost == []
    directory.lose("gpu-b", "unreachable", epoch=new.epoch)
    assert directory.session("gpu-b").lost_reason == "unreachable" and lost == ["gpu-b"]
