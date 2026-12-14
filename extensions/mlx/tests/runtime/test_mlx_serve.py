"""``ExtServer``: the served name always; with ops, each optimisation the model's options name
(or the op's own binding) is applied when the checks pass, otherwise the model serves stock; an
unknown op, an op with no plug point or options that are not a JSON object stop the start."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("mlx.core")

import omnia_ext_mlx  # noqa: E402
from mlx_fakes import Checks, Names  # noqa: E402
from omnia_ext_mlx.runtime.serve import ExtServer  # noqa: E402
from omnia_ext_mlx.system.checks import CheckReport  # noqa: E402
from omnia_kernels.core.dispatch import DeviceInfo  # noqa: E402
from omnia_kernels.core.extension import Extension  # noqa: E402
from omnia_kernels.core.extension_registry import ExtensionRegistry  # noqa: E402
from omnia_kernels.core.registry import KernelConfigError  # noqa: E402

APPLIED: list = []
FAKES = ExtensionRegistry("mlx")


@FAKES.register
class _Binding(Extension):
    id = "qmv4"
    ops = ("qmv4",)

    def apply(self, ctx, additional_config):
        APPLIED.append((self.id, ctx, dict(additional_config)))
        return True


@FAKES.register
class _Wiring(_Binding):
    id = "qwen3.qmv4_mlp"


ARGS = ["--ops", "qmv4", "--", "--model", "/m", "--port", "9"]
ON = CheckReport(True, device=DeviceInfo("metal", "apple-m4"))


def _run(argv, report, names=None, extensions=FAKES):
    served = []
    APPLIED.clear()
    ExtServer(argv, checks=Checks(report), extensions=extensions, names=names or Names(),
              stock=served.append).run()
    return served


def test_the_served_name_is_applied_with_or_without_ops():
    names = Names()

    served = _run(["--served-model-name", "qwen3-4b", "--", "--model", "/m"],
                  CheckReport(False, "no Metal device"), names)

    assert names.applied == ["qwen3-4b"] and served == [["--model", "/m"]] and APPLIED == []


def test_the_op_s_own_binding_runs_when_no_optimisation_is_named():
    _run(ARGS, ON)

    assert [(id_, ctx.engine, ctx.device.arch) for id_, ctx, _ in APPLIED] == [
        ("qmv4", "mlx", "apple-m4")]


def test_the_model_s_options_pick_the_optimisation():
    config = '{"qwen3.qmv4_mlp": {"impl": "metal_v1"}, "fused": {"x": 1}}'

    served = _run(["--ops", "qmv4", "--additional-config", config, "--", "--model", "/m"], ON)

    ((id_, _ctx, options),) = APPLIED
    assert served == [["--model", "/m"]] and id_ == "qwen3.qmv4_mlp"
    assert options == {"qwen3.qmv4_mlp": {"impl": "metal_v1"}, "fused": {"x": 1}}


def test_failed_checks_serve_stock(capsys):
    served = _run(ARGS, CheckReport(False, "no Metal device"))

    assert served == [["--model", "/m", "--port", "9"]] and APPLIED == []
    assert "serving stock: no Metal device" in capsys.readouterr().err


def test_our_log_lines_are_printed_once():
    _run(ARGS, CheckReport(False, "no Metal device"))

    assert not logging.getLogger("omnia_ext_mlx").propagate
    assert not logging.getLogger("omnia_kernels").propagate


def test_an_unknown_op_stops_the_start_before_serving():
    with pytest.raises(KernelConfigError, match="unknown op 'nope'"):
        _run(["--ops", "nope", "--"], CheckReport(False, "no Metal device"))


def test_an_op_without_a_plug_point_here_stops_the_start():
    with pytest.raises(KernelConfigError, match="no plug point for qmv4"):
        _run(ARGS, ON, extensions=ExtensionRegistry("mlx"))


@pytest.mark.parametrize("text", ["not json", "[1, 2]"])
def test_additional_config_must_be_a_json_object(text):
    with pytest.raises(KernelConfigError, match="--additional-config"):
        ExtServer(["--additional-config", text, "--"])


def test_the_package_entry_point_runs_the_launcher(monkeypatch):
    ran = []
    monkeypatch.setattr(ExtServer, "run", lambda self: ran.append(self._stock_args))

    omnia_ext_mlx.main(["--", "--model", "/m"])

    assert ran == [["--model", "/m"]]
