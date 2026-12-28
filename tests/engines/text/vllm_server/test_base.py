"""``VllmServerEngine``: what the engines that start vLLM's own server have in common."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.engines.base import Batching
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.text.vllm_server.base import VllmServerEngine
from tests.engines.launches import flag


class _Server(VllmServerEngine):
    registry_name = "a_server"
    default_max_num_seqs = 12

    def launch(self, model, device, env, port) -> WorkerLaunch: ...


def _model(**options) -> ServedModel:
    return ServedModel(id="qwen", kind="text", mode="gpu", options={"model": "/w/qwen", **options})


def _command(tmp_path, model, *flags) -> tuple[str, ...]:
    return _Server().command(model, EngineEnv(tmp_path, tmp_path / "models"), 9000, *flags)


def test_which_engines_start_it():
    """Each a peer of the other: neither is the other with something taken away."""
    here = {name for name, engine in ENGINES.items() if issubclass(engine, VllmServerEngine)}
    assert here == {name for name, engine in ENGINES.items()
                    if engine.gauges == VllmServerEngine.gauges} and len(here) > 1
    assert all(ENGINES.get(name).__bases__ == (VllmServerEngine,) for name in here)


def test_its_command_is_vllm_s_then_an_engine_s_flags_then_what_people_add(tmp_path):
    model = dataclasses.replace(_model(extra_args=("--seed", "1")), ctx_size=8192,
                                server_args=("--enforce-eager",))
    assert _command(tmp_path, model, "--a-flag", "2")[1:] == (
        "-m", "vllm.entrypoints.cli.main", "serve", "/w/qwen", "--host", "127.0.0.1", "--port",
        "9000", "--served-model-name", "qwen", "--max-model-len", "8192", "--max-num-seqs", "12",
        "--a-flag", "2", "--enforce-eager", "--seed", "1")


def test_only_a_catalog_model_is_kept_from_the_hub(tmp_path):
    env = EngineEnv(tmp_path, tmp_path / "models")
    assert _Server().hub_env(_model(), env) == {}
    assert _Server().hub_env(_model(offline=True), env) == env.hub(offline=True)


def test_each_request_has_a_window_of_its_own():
    assert _Server().context_tokens(_model()) == 4096
    assert _Server().context_tokens(dataclasses.replace(_model(), ctx_size=9000,
                                                        parallel=3)) == 9000


class TestContinuousBatching:
    """Up to ``--max-num-seqs``, always passed, so the gateway admits exactly what the engine
    batches."""

    def test_the_engine_s_own_number_by_default(self):
        assert _Server.batching is Batching.CONTINUOUS
        assert _Server().sequence_limit(_model()) == 12

    def test_parallel_wins(self):
        model = dataclasses.replace(_model(extra_args=["--max-num-seqs", "64"]), parallel=8)
        assert _Server().sequence_limit(model) == 8

    @pytest.mark.parametrize("extra, limit", [
        (["--max-num-seqs", "64"], 64), (["--max-num-seqs=48"], 48),
        (["--max-num-seqs", "16", "--max-num-seqs=32"], 32)])  # the last one, as in vLLM
    def test_then_the_one_in_its_arguments(self, tmp_path, extra, limit):
        model = _model(extra_args=extra)
        assert _Server().sequence_limit(model) == limit
        assert flag(_command(tmp_path, model), "--max-num-seqs") == str(limit)

    @pytest.mark.parametrize("extra", [["--max-num-seqs"], ["--max-num-seqs=many"]])
    def test_a_value_it_cannot_read_leaves_the_default(self, extra):
        assert _Server().sequence_limit(_model(extra_args=extra)) == 12
