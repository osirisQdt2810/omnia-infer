"""``WorkerPoolFactory`` gives a pool that may run several replicas a router built from
``[routing]``; a pool of one has none; a ``[routing]`` that cannot build stops ``serve``."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.errors import ConfigError
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.server.bootstrap.container import Container
from tests.server.services.test_pool_factory import _env, _factory, _home

QWEN = "qwen2.5-14b-instruct"


def _write(tmp_path, config: str) -> None:
    _home(tmp_path).config_file.parent.mkdir(parents=True, exist_ok=True)
    _home(tmp_path).config_file.write_text(config, encoding="utf-8")


def _pool(tmp_path, config=""):
    _write(tmp_path, config)
    spec = ModelCatalog().get(QWEN)
    variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, _env("cuda"))
    return _factory(tmp_path, _env("cuda")).build(spec, Mode.GPU, variant).pool


def _profile(router):
    return ([f.registry_name for f in router._filters],
            [(s.registry_name, w) for s, w in router._scorers],
            router._picker.registry_name, router.detector.mode, router.detector.waiting)


def test_a_pool_of_one_replica_has_no_router(tmp_path):
    assert _pool(tmp_path, '[routing]\npicker = "round_robin"\n').router is None


def test_a_pool_of_two_gets_the_defaults(tmp_path):
    router = _pool(tmp_path, f'[replicas."{QWEN}"]\nmax = 2\n').router
    assert _profile(router) == (["free_slot", "balanced"],
                                [("prefix", 2.0), ("session", 1.0), ("load", 1.0)],
                                "max_score", "shadow", 8)
    assert router.model == QWEN


def test_its_own_table_is_laid_over_routing(tmp_path):
    config = (f'[replicas."{QWEN}"]\nmax = 2\n[routing]\nsaturation = "enforce"\n'
              f'[routing."{QWEN}"]\nfilters = []\nscorers = {{ load = 1.0 }}\n')
    assert _profile(_pool(tmp_path, config).router) == ([], [("load", 1.0)], "max_score",
                                                         "enforce", 8)


def test_a_hand_pool_of_two_gets_one_too(tmp_path):
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec

    _write(tmp_path, '[replicas."m"]\nmax = 2\n[routing."m"]\npicker = "round_robin"\n')
    hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                         options={"model": "repo/m"})
    router = _factory(tmp_path, _env("cuda")).build_hand(hand).pool.router
    assert router._picker.registry_name == "round_robin"


def test_check_routing_refuses_an_unknown_picker(tmp_path):
    _write(tmp_path, '[routing."qwen"]\npicker = "fastest"\n')
    with pytest.raises(ConfigError, match="unknown router picker 'fastest'"):
        _factory(tmp_path, _env("cuda")).check_routing()
    _write(tmp_path, '[routing]\nscorers = { nope = 1.0 }\n')
    with pytest.raises(ConfigError, match="unknown router scorer 'nope'"):
        _factory(tmp_path, _env("cuda")).check_routing()


def test_serve_checks_it_before_it_starts(tmp_path):
    _write(tmp_path, '[routing]\npicker = "fastest"\n')
    with pytest.raises(ConfigError, match="unknown router picker 'fastest'"):
        Container(tmp_path).check_context()
