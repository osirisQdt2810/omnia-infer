"""What every engine checks before it runs: the platform, and each option's name and type."""

from __future__ import annotations

import pytest

import omnia_infer.platforms  # noqa: F401 - registration
from omnia_infer.config import ConfigError, CpuBusyOverride
from omnia_infer.engines import ENGINES
from tests.helpers import fake_probe, spec


class TestConfigIsChecked:
    def test_an_engine_refuses_a_platform_it_does_not_run_on(self, paths):
        with pytest.raises(ConfigError, match="runs on apple"):
            ENGINES.get("mlx")(spec(engine="mlx"), fake_probe(backend="nvidia"), paths)

    def test_an_unknown_option_is_refused(self, paths):
        with pytest.raises(ConfigError, match="unknown option"):
            ENGINES.get("vllm")(spec(max_len=9), fake_probe(), paths)

    def test_a_missing_required_option_is_refused(self, paths):
        s = spec()
        s.options.pop("model")
        with pytest.raises(ConfigError):
            ENGINES.get("vllm")(s, fake_probe(), paths)

    def test_a_list_option_is_read_as_a_tuple(self, paths):
        engine = ENGINES.get("vllm")(spec(extra_args=["--enforce-eager"]), fake_probe(), paths)
        assert engine.options.extra_args == ("--enforce-eager",)

    @pytest.mark.parametrize("options", [
        {"extra_args": "--threads 4"},  # split into characters, it would pass eleven arguments
        {"extra_args": ["--threads", 4]},
        {"max_model_len": "4096"},
        {"max_model_len": 4096.0},
        {"max_model_len": True},
        {"gpu_memory_utilization": "0.5"},
        {"model": 14},
    ])
    def test_an_option_of_the_wrong_type_is_refused(self, paths, options):
        with pytest.raises(ConfigError, match=f"option {next(iter(options))!r} must be"):
            ENGINES.get("vllm")(spec(**options), fake_probe(), paths)

    def test_a_switch_takes_true_or_false_only(self, paths):
        with pytest.raises(ConfigError, match="true or false"):
            ENGINES.get("diffusers")(spec(kind="image", engine="diffusers", cpu_offload="no"),
                                     fake_probe(), paths)

    def test_a_busy_cpu_option_is_checked_with_the_others(self, paths):
        """At startup, not at the first start on a busy CPU, hours later."""
        bad = CpuBusyOverride(options={"max_len": 9})
        with pytest.raises(ConfigError, match="when_cpu_busy: unknown option"):
            ENGINES.get("vllm")(spec(when_cpu_busy=bad), fake_probe(), paths)

    def test_a_whole_number_is_a_fine_fraction(self, paths):
        engine = ENGINES.get("vllm")(spec(gpu_memory_utilization=1), fake_probe(), paths)
        assert isinstance(engine.options.gpu_memory_utilization, float)
