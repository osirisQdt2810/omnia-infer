"""``WorkerPoolFactory`` gives a pool that may run several replicas its routing profile from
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
CPU_MODEL = "qwen3-1.7b-q4_k_m"


def _write(tmp_path, config: str) -> None:
    _home(tmp_path).config_file.parent.mkdir(parents=True, exist_ok=True)
    _home(tmp_path).config_file.write_text(config, encoding="utf-8")


def _pool(tmp_path, config=""):
    _write(tmp_path, config)
    spec = ModelCatalog().get(QWEN)
    variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, _env("cuda"))
    return _factory(tmp_path, _env("cuda")).build(spec, Mode.GPU, variant).pool


def _profile(settings):
    return (list(settings.filters), list(settings.scorers), settings.picker,
            settings.saturation, settings.saturation_waiting)


def test_a_pool_of_one_replica_has_no_routing_profile(tmp_path):
    assert _pool(tmp_path, '[routing]\npicker = "round_robin"\n').routing is None


def test_a_pool_of_two_gets_the_defaults(tmp_path):
    pool = _pool(tmp_path, f'[replicas."{QWEN}"]\nmax = 2\n')
    assert _profile(pool.routing) == (["free_slot", "balanced"],
                                      [("prefix", 2.0), ("session", 1.0), ("load", 1.0)],
                                      "max_score", "shadow", 8)
    assert pool.chooser.model == QWEN


def test_its_own_table_is_laid_over_routing(tmp_path):
    config = (f'[replicas."{QWEN}"]\nmax = 2\n[routing]\nsaturation = "enforce"\n'
              f'[routing."{QWEN}"]\nfilters = []\nscorers = {{ load = 1.0 }}\n')
    assert _profile(_pool(tmp_path, config).routing) == ([], [("load", 1.0)], "max_score",
                                                         "enforce", 8)


def test_a_hand_pool_of_two_gets_one_too(tmp_path):
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec

    _write(tmp_path, '[replicas."m"]\nmax = 2\n[routing."m"]\npicker = "round_robin"\n')
    hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                         options={"model": "repo/m"})
    routing = _factory(tmp_path, _env("cuda")).build_hand(hand).pool.routing
    assert routing.picker == "round_robin"


def test_a_cpu_pool_has_none_whatever_its_replicas(tmp_path):
    """It never scales out: a profile would only read each request for a choice of one."""
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec

    _write(tmp_path, f'[replicas."{CPU_MODEL}"]\nmax = 2\n[replicas."m"]\nmax = 2\n')
    spec = ModelCatalog().get(CPU_MODEL)
    variant = ModelOffer(BackendResolver()).resolve(spec, Mode.CPU, _env("cpu"))
    factory = _factory(tmp_path, _env("cpu"))
    pool = factory.build(spec, Mode.CPU, variant).pool
    hand = HandModelSpec(id="m", kind="text", engine="llamacpp", required_mib=1000,
                         probe="cpu", options={"model": "repo/m"})
    assert pool.max_replicas == 2 and pool.routing is None
    assert factory.build_hand(hand).pool.routing is None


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


def test_fair_queues_reach_every_pool_catalog_or_hand(tmp_path):
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec

    _write(tmp_path, "")
    factory = _factory(tmp_path, _env("cuda"))
    spec = ModelCatalog().get(QWEN)
    variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, _env("cuda"))
    assert not factory.build(spec, Mode.GPU, variant).pool.fair_queues
    factory.fair_queues = True
    assert factory.build(spec, Mode.GPU, variant).pool.fair_queues
    hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                         options={"model": "repo/m"})
    assert factory.build_hand(hand).pool.fair_queues
