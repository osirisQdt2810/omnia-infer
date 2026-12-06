"""faster-whisper: on CUDA when the GPU is NVIDIA's, on the CPU everywhere else."""

from __future__ import annotations

import os
import sys

import pytest

from omnia_infer.config import ConfigError
from omnia_infer.engines import ENGINES
from tests.helpers import fake_probe, gpu, spec

SPEECH = "whisper-small.en"


def _engine(paths, backend="nvidia", **options):
    options.setdefault("model", SPEECH)
    model = spec(id=SPEECH, kind="stt", engine="faster_whisper", required_mib=1500, **options)
    return ENGINES.get("faster_whisper")(model, fake_probe(backend=backend), paths)


def _fetched(paths, name=SPEECH):
    folder = paths.model_cache / "whisper" / name
    folder.mkdir(parents=True)
    for file in ("model.bin", "config.json"):
        (folder / file).write_bytes(b"x")
    return folder


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


class TestTheCommand:
    def test_an_nvidia_gpu_runs_it_on_cuda_in_float16(self, paths):
        folder = _fetched(paths)
        argv = _engine(paths).command(gpu(0))
        assert argv[3:5] == ["speech-engine", "omnia_infer.workers.whisper_server"]
        assert (_arg(argv, "--device"), _arg(argv, "--compute-type")) == ("cuda", "float16")
        assert _arg(argv, "--model-dir") == str(folder) and _arg(argv, "--model-id") == SPEECH

    @pytest.mark.parametrize("backend", ["cpu", "apple", "rocm", "vulkan"])
    def test_anything_else_runs_it_on_the_cpu_in_int8(self, paths, backend):
        _fetched(paths)
        argv = _engine(paths, backend=backend).command(gpu(0, backend=backend))
        assert (_arg(argv, "--device"), _arg(argv, "--compute-type")) == ("cpu", "int8")

    def test_float16_asked_for_on_a_cpu_becomes_int8(self, paths):
        _fetched(paths)
        argv = _engine(paths, backend="cpu", compute_type="int8_float16").command(
            gpu(0, backend="cpu"))
        assert _arg(argv, "--compute-type") == "int8"

    def test_an_absolute_folder_is_used_as_it_is(self, paths, tmp_path):
        folder = _fetched(paths, "elsewhere")
        argv = _engine(paths, model=str(folder)).command(gpu(0))
        assert _arg(argv, "--model-dir") == str(folder)

    def test_a_missing_model_names_the_command_that_fetches_it(self, paths):
        with pytest.raises(ConfigError, match="omnia-infer models fetch whisper-small.en"):
            _engine(paths).command(gpu(0))


class TestTheCudaLibraries:
    def test_on_cuda_they_lead_the_library_path_and_are_named_to_the_worker(self, paths):
        _fetched(paths)
        engine = _engine(paths, cuda_libs="/home/libs")
        name = ("PATH" if sys.platform == "win32" else
                "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        assert engine.environment(gpu(0))[name].split(os.pathsep)[0] == "/home/libs"
        assert _arg(engine.command(gpu(0)), "--dll-dir") == "/home/libs"

    def test_on_the_cpu_they_are_not_loaded(self, paths):
        _fetched(paths)
        engine = _engine(paths, backend="cpu", cuda_libs="/home/libs")
        assert "--dll-dir" not in engine.command(gpu(0, backend="cpu"))
        env = engine.environment(gpu(0, backend="cpu"))
        assert "/home/libs" not in env.get("LD_LIBRARY_PATH", "") + env.get("PATH", "")


class TestTheDevice:
    @pytest.mark.parametrize("backend, need", [("nvidia", 1500), ("apple", 1500),
                                               ("cpu", 1500), ("rocm", 0), ("vulkan", 0)])
    def test_it_takes_no_gpu_memory_where_it_runs_on_the_cpu_beside_a_gpu(self, paths,
                                                                         backend, need):
        engine = _engine(paths, backend=backend)
        assert engine.device_need(engine.spec) == need
        assert engine.required_mib == need


@pytest.mark.parametrize("options, message", [
    ({"compute_type": "fp8"}, "compute_type must be one of"),
    ({"beam_size": 0}, "beam_size 1 or more"),
    ({"model": ""}, "no model to serve"),
    ({"bogus": 1}, "unknown option"),
])
def test_options_it_cannot_run_are_refused(paths, options, message):
    with pytest.raises(ConfigError, match=message):
        _engine(paths, **options)


@pytest.mark.parametrize("backend", ["rocm", "vulkan"])
def test_on_the_cpu_beside_a_busy_shared_gpu_it_still_starts(paths, backend):
    """It needs no free device there: another user's job on the card does not refuse it."""
    busy = gpu(0, used=20000, util=90, busy=True, backend=backend)
    engine = ENGINES.get("faster_whisper")(
        spec(id=SPEECH, kind="stt", engine="faster_whisper", required_mib=1500, model=SPEECH),
        fake_probe([busy], backend=backend), paths)
    assert not engine.computes_on_device()
    assert engine.probe.pick(0, (), computes=False) == busy
    assert engine.probe.pick(0, ()) is None  # what a model computing there would get


@pytest.mark.parametrize("probe, on_gpu", [("nvidia", True), ("apple", False), ("rocm", False),
                                           ("vulkan", False), ("cpu", False)])
def test_it_computes_on_a_gpu_only_through_cuda(paths, probe, on_gpu):
    """What a GPU stop stops: on a Mac it is placed on the one device, and computes on its
    CPU."""
    engine = ENGINES.get("faster_whisper")(spec(kind="stt", engine="faster_whisper", model="w"),
                                           fake_probe(backend=probe), paths)
    assert engine.on_gpu is on_gpu
