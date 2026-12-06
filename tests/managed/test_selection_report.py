"""``selection`` in /capabilities and GET /setup: 0.4's keys, and each model with its mode and
where it runs."""

from __future__ import annotations

from omnia_infer.config import (
    AppConfig,
    DevicesConfig,
    ManagedConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)
from omnia_infer.managed import SelectionReport

GEMMA, TURBO = "gemma-4-26b-a4b-it", "whisper-large-v3-turbo"


def _config(tmp_path, models, probe="nvidia", managed=None):
    return AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe=probe),
                     tuple(models), home=tmp_path, managed=managed)


def _spec(model_id, kind, engine, port, probe=""):
    return ModelSpec(model_id, kind, engine, port, options={"model": "m"}, probe=probe)


MIXED = ManagedConfig(ModelChoice(GEMMA, "gpu"), (ModelChoice(TURBO, "cpu"),))
SERVED = [_spec(GEMMA, "text", "llamacpp", 9001), _spec(TURBO, "stt", "faster_whisper", 9002,
                                                        probe="cpu")]


def test_a_managed_home_reports_each_model_with_its_mode_and_where_it_runs(tmp_path):
    managed, selection = SelectionReport().report(_config(tmp_path, SERVED, managed=MIXED),
                                                  "gpu")
    assert managed is True
    assert selection == {
        "mode": "gpu", "text": GEMMA, "stt": [TURBO],
        "choices": {"text": {"model": GEMMA, "mode": "gpu", "runs_on": "gpu", "viable": True},
                    "stt": [{"model": TURBO, "mode": "cpu", "runs_on": "cpu",
                             "viable": False}]},
        "on_gpu": [GEMMA]}


def test_where_the_gateway_placed_a_model_wins_over_its_config(tmp_path):
    """A GPU that could not be probed: the gateway serves on the CPU, and says so."""
    _managed, selection = SelectionReport().report(
        _config(tmp_path, SERVED, managed=MIXED), "cpu", on_gpu={GEMMA: False, TURBO: False})
    assert selection["choices"]["text"]["runs_on"] == "cpu" and selection["on_gpu"] == []


def test_speech_in_gpu_mode_off_cuda_runs_on_the_cpu(tmp_path):
    """A 0.4 home on a Mac: its speech model is placed by the Apple probe, on the CPU."""
    managed = ManagedConfig.of_mode("gpu", "qwen3-1.7b-q4_k_m", (TURBO,))
    served = [_spec("qwen3-1.7b-q4_k_m", "text", "llamacpp", 9001),
              _spec(TURBO, "stt", "faster_whisper", 9002)]
    _managed, selection = SelectionReport().report(
        _config(tmp_path, served, probe="apple", managed=managed), "gpu")
    assert selection["choices"]["stt"][0] == {"model": TURBO, "mode": "gpu", "runs_on": "cpu",
                                              "viable": False}
    assert selection["on_gpu"] == ["qwen3-1.7b-q4_k_m"]


def test_no_model_yet_is_the_homes_mode(tmp_path):
    _managed, selection = SelectionReport().report(
        _config(tmp_path, [], managed=ManagedConfig()), "gpu")
    assert selection == {"mode": "gpu", "text": "", "stt": [],
                         "choices": {"text": None, "stt": []}, "on_gpu": []}


def test_a_hand_config_reports_its_models_its_image_one_too(tmp_path):
    served = [_spec("qwen", "text", "llamacpp", 9001),
              _spec("sdxl", "image", "diffusers", 9003)]
    managed, selection = SelectionReport().report(_config(tmp_path, served), "gpu")
    assert managed is False
    assert selection["choices"]["image"] == {"model": "sdxl", "mode": "gpu", "runs_on": "gpu",
                                             "viable": None}
    assert selection["on_gpu"] == ["qwen", "sdxl"]


def test_no_config_is_nothing_served(tmp_path):
    assert SelectionReport().report(None, "cpu") == (False, {
        "mode": "cpu", "text": "", "stt": [], "choices": {"text": None, "stt": []},
        "on_gpu": []})
