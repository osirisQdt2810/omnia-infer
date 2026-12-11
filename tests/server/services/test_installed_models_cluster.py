"""``InstalledModels`` over a cluster: the engine prepared and the weights present together on one
live node make the model usable here; split over two nodes they do not; without a cluster
nothing changes."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.server.services.failures import ModelNotInstalled, ModelNotPrepared
from tests.server.services.test_installed_models import QWEN, _installed


class Cluster:
    """Nodes, each ``(engines, models)``."""

    def __init__(self, *nodes):
        self.nodes = nodes

    def holds(self, engine, mode, model):
        return any((engine, mode) in engines and model in models for engines, models in self.nodes)


def test_a_model_held_only_by_a_node_is_usable(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=())
    installed.cluster = Cluster(({("llamacpp", "gpu")}, {QWEN}))
    assert installed.resolve("text", QWEN, Mode.GPU) == ModelRef(QWEN, Mode.GPU)
    with pytest.raises((ModelNotInstalled, ModelNotPrepared)):
        installed.resolve("text", QWEN, Mode.CPU)


def test_the_engine_and_the_weights_on_two_nodes_are_not_usable(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=())
    installed.cluster = Cluster(({("llamacpp", "gpu")}, set()), (set(), {QWEN}))
    with pytest.raises((ModelNotInstalled, ModelNotPrepared)):
        installed.resolve("text", QWEN, Mode.GPU)


def test_without_a_cluster_only_this_machine_counts(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=(QWEN,))
    assert installed.cluster is None
    with pytest.raises(ModelNotPrepared):
        installed.resolve("text", QWEN, Mode.GPU)
