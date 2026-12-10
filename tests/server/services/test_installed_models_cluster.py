"""``InstalledModels`` over a cluster: an engine prepared and weights present only on a live node
make the model usable here; without a cluster nothing changes."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.server.services.failures import ModelNotInstalled, ModelNotPrepared
from tests.server.services.test_installed_models import QWEN, _installed


class Cluster:
    def __init__(self, engines=(), models=()):
        self.engines, self.models = set(engines), set(models)

    def holds_engine(self, engine, mode):
        return (engine, mode) in self.engines

    def holds_model(self, model):
        return model in self.models


def test_a_model_held_only_by_a_node_is_usable(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=())
    installed.cluster = Cluster({("llamacpp", "gpu")}, {QWEN})
    assert installed.resolve("text", QWEN, Mode.GPU) == ModelRef(QWEN, Mode.GPU)
    with pytest.raises(ModelNotPrepared):
        installed.resolve("text", QWEN, Mode.CPU)


def test_weights_on_no_node_are_not_installed(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=())
    installed.cluster = Cluster({("llamacpp", "gpu")})
    with pytest.raises(ModelNotInstalled):
        installed.resolve("text", QWEN, Mode.GPU)


def test_without_a_cluster_only_this_machine_counts(tmp_path):
    installed, _manager, _factory = _installed(tmp_path, prepared=(), weights=(QWEN,))
    assert installed.cluster is None
    with pytest.raises(ModelNotPrepared):
        installed.resolve("text", QWEN, Mode.GPU)
