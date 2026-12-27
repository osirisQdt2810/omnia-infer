"""``MlxEngine``: the extension's launcher whenever the env holds it, answering to the model's id
and running the model's ops (D41, the argv says so: D14); the stock server in an env without
it; its plan's extension steps; and where a catalog pick's weights are found."""

from __future__ import annotations

import os
import types

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import OUR_CODE_PTH, EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import (
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.text.backends.mlx.engine import MlxEngine

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384)
STOCK_ARGS = ("--model", "/models/qwen/mlx", "--host", "127.0.0.1", "--port", "8123",
              "--max-tokens", "512")


def _model(extensions=(), additional_config=None, model_id="qwen3-4b") -> ServedModel:
    return ServedModel(id=model_id, kind="text", mode="gpu",
                       options={"model": "/models/qwen/mlx"}, extensions=extensions,
                       additional_config=additional_config or {})


def _env(tmp_path, *, with_extension: bool) -> EngineEnv:
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    if with_extension:  # as WorkerPackage leaves it: the environment names the copy of our code
        copy = tmp_path / "worker-pkg"
        (copy / "omnia_ext/mlx").mkdir(parents=True)
        (copy / "omnia_ext/mlx/__main__.py").touch()
        env.site_dir.mkdir(parents=True)
        (env.site_dir / OUR_CODE_PTH).write_text(str(copy), encoding="utf-8")
    return env


def test_extensions_run_the_extension_s_launcher_with_the_stock_arguments(tmp_path):
    env = _env(tmp_path, with_extension=True)

    argv = MlxEngine().launch(_model(("qmv4", "other")), APPLE, env, 8123).argv

    assert argv == (str(env.python), "-m", "omnia_ext.mlx", "--served-model-name",
                    "qwen3-4b", "--ops", "qmv4,other", "--", *STOCK_ARGS)


def test_each_model_s_own_options_reach_its_launcher(tmp_path):
    """One optimisation, two models, each with its own options (D41: never a global switch)."""
    env = _env(tmp_path, with_extension=True)
    engine = MlxEngine()

    fast = engine.launch(_model(("qmv4",), {"qmv4": {"impl": "metal_v1"}}, "a"), APPLE, env,
                         1).argv
    stock = engine.launch(_model(("qmv4",), {"qmv4": {"impl": "reference"}}, "b"), APPLE, env,
                          2).argv
    plain = engine.launch(_model(("qmv4",), model_id="c"), APPLE, env, 3).argv

    def config(argv):
        return argv[argv.index("--additional-config") + 1]

    assert config(fast) == '{"qmv4":{"impl":"metal_v1"}}'
    assert config(stock) == '{"qmv4":{"impl":"reference"}}'
    assert "--additional-config" not in plain and plain[plain.index("--ops") + 1] == "qmv4"


def test_options_without_ops_are_not_passed(tmp_path):
    argv = MlxEngine().launch(_model((), {"qmv4": {"impl": "x"}}), APPLE,
                              _env(tmp_path, with_extension=True), 1).argv

    assert "--additional-config" not in argv and "--ops" not in argv


def test_without_extensions_the_launcher_only_answers_to_the_model_s_id(tmp_path):
    env = _env(tmp_path, with_extension=True)

    launch = MlxEngine().launch(_model(), APPLE, env, 8123)

    assert launch.argv == (str(env.python), "-m", "omnia_ext.mlx",
                           "--served-model-name", "qwen3-4b", "--", *STOCK_ARGS)
    assert dict(launch.env) == {"HF_HUB_CACHE": os.path.join(str(tmp_path / "models"),
                                                             "huggingface", "hub")}


def test_an_env_without_the_extension_serves_stock(tmp_path):
    env = _env(tmp_path, with_extension=False)

    argv = MlxEngine().launch(_model(("qmv4",)), APPLE, env, 8123).argv

    assert argv == (str(env.python), "-m", "mlx_lm.server", *STOCK_ARGS)


def test_the_plan_is_the_lock_alone():
    """The extension travels with our own code, not with the engine's packages."""
    steps = MlxEngine().requirements(Mode.GPU, MAC).steps

    assert [type(step) for step in steps] == [PythonRequirement, PipLockRequirement]


def test_a_catalog_pick_s_weights_are_its_variant_s_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="mlx/config.json"),))
    engine = MlxEngine()

    assert engine.catalog_options(variant, Mode.GPU, tmp_path / "qwen") == {
        "model": str(tmp_path / "qwen" / "mlx")}
    variant.assets = ()
    assert engine.catalog_options(variant, Mode.GPU, tmp_path / "qwen") == {}
