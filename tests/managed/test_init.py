"""``init``: a managed home's config from a packaged preset, valid as ``serve`` validates it."""

from __future__ import annotations

import pytest

from omnia_infer.config import AppConfig, ConfigError
from omnia_infer.devices import Device, DeviceProbe, Host, Reason, Support
from omnia_infer.engines import ENGINES
from omnia_infer.managed import Capabilities, LlamaCppBuilds, ManagedHome, ManagedInit, ModelCatalog
from omnia_infer.managed.init import Selection

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


def _probe(name, answer, memory=16384):
    return type(f"Fake{name.title()}Probe", (DeviceProbe,), {
        "registry_name": name, "priority": 90 if name == "cpu" else 10,
        "available": classmethod(lambda cls: True),
        "support": classmethod(lambda cls, host: answer),
        "list_devices": lambda self: [Device(name, 0, name, memory)],
    })


def capabilities(system="windows", arch="x86_64", gpu=None):
    probes = [_probe("cpu", Support.ready("cpu"))]
    if gpu is not None:
        probes.append(_probe("gpu", gpu))
    builds = LlamaCppBuilds()
    return Capabilities(probes, ModelCatalog(), builds,
                        host=Host(system, arch, builds.cuda_needed(system, arch)), speech=True)


MODEL = "qwen3-1.7b-q4_k_m"
TEXT = Selection("cpu", MODEL)
GPU = Selection("gpu", MODEL)


def _load(home):
    return AppConfig.load(home.config_file, home=home.root)


class TestTheConfig:
    def test_it_loads_and_passes_the_checks_serve_makes(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        config = _load(home)
        [spec] = config.models
        ENGINES.get(spec.engine).check_platform(spec, config.devices.probe)
        ENGINES.get(spec.engine).check_options(spec)
        assert (config.devices.probe, config.devices.exclusive) == ("cpu", True)
        assert (spec.id, spec.engine, spec.required_mib) == (MODEL, "llamacpp", 1700)

    def test_its_ports_are_free_and_distinct(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        config = _load(home)
        assert config.server.port != config.models[0].port
        assert config.server.host == "127.0.0.1"

    def test_a_given_port_is_the_gateways(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, 18741)
        config = _load(home)
        assert config.server.port == 18741 and config.models[0].port != 18741

    def test_everything_it_points_at_is_in_the_home(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        config = _load(home)
        options = config.models[0].options
        build = LlamaCppBuilds().find(Host("windows", "x86_64"), "cpu")
        assert options["binary"] == str(home.binary(build))
        assert options["model"] == str(home.model_path(ModelCatalog().get(MODEL)))
        assert config.paths.state == home.paths.state
        assert options["extra_args"] == ["--reasoning", "off"]
        assert options["gpu_layers"] == 0

    def test_a_windows_path_survives_toml(self):
        """A backslash in a TOML basic string is an escape: written raw, the config would not
        load, or would load another path."""
        path = r"C:\Users\learner\AppData\omnia-infer\state"
        text = ManagedInit.render({"paths": {"state": path}}, "test")
        assert tomllib.loads(text)["paths"]["state"] == path


class TestTheGpuMode:
    @pytest.mark.parametrize("backend, probe", [("cuda", "nvidia"), ("vulkan", "vulkan")])
    def test_the_probe_follows_the_backend(self, tmp_path, backend, probe):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities(gpu=Support.ready(backend))).write(home, GPU, None)
        config = _load(home)
        assert config.devices.probe == probe and config.models[0].options["gpu_layers"] == 999
        assert home.mode() == "gpu"

    def test_metal_runs_on_the_apple_probe(self, tmp_path):
        home = ManagedHome(tmp_path)
        caps = capabilities("macos", "arm64", gpu=Support.ready("metal"))
        ManagedInit(caps).write(home, GPU, None)
        assert _load(home).devices.probe == "apple"

    def test_the_model_declares_what_it_needs_wherever_it_runs(self, tmp_path):
        """A Vulkan GPU's memory is unknown, which never keeps a model from it."""
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities(gpu=Support.ready("vulkan"))).write(home, GPU, None)
        assert _load(home).models[0].required_mib == 1700

    def test_an_unsupported_gpu_is_refused_with_its_reason(self, tmp_path):
        home = ManagedHome(tmp_path)
        old = Support.refused(Reason.DRIVER_TOO_OLD, "NVIDIA driver supports CUDA 11.8")
        with pytest.raises(ConfigError, match="gpu mode cannot run here: NVIDIA driver supports "
                                              r"CUDA 11.8 \[driver_too_old\]"):
            ManagedInit(capabilities(gpu=old)).write(home, GPU, None)
        assert not home.config_file.exists()


class TestRefusals:
    def test_an_unknown_model_is_refused(self, tmp_path):
        with pytest.raises(ConfigError, match="no pinned model 'nope'"):
            ManagedInit(capabilities()).write(ManagedHome(tmp_path), Selection("cpu", "nope"),
                                              None)

    def test_a_config_that_would_not_load_is_never_put_in_place(self, tmp_path, monkeypatch):
        """Switching modes rewrites the config: a broken one would leave the home unservable."""
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        before = home.config_file.read_text(encoding="utf-8")
        monkeypatch.setattr(ManagedInit, "_preset", staticmethod(
            lambda mode: {"server": {"host": "127.0.0.1", "bogus": 1}, "devices": {},
                          "models": [{"kind": "text", "engine": "llamacpp", "options": {}}]}))
        with pytest.raises(ConfigError, match="bogus"):
            ManagedInit(capabilities()).write(home, TEXT, None)
        assert home.config_file.read_text(encoding="utf-8") == before
        assert not home.config_file.with_name("config.toml.tmp").exists()


class TestTheSelection:
    def test_a_home_with_no_model_yet_validates_and_serves_nothing(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, Selection("cpu"), None)
        config = _load(home)
        assert config.models == () and config.managed.mode == "cpu"
        assert (config.managed.text, config.managed.stt) == ("", ())
        assert home.mode() == "cpu" and home.selection() == config.managed

    def test_keep_preserves_what_an_operator_tuned(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, 18741)
        text = home.config_file.read_text(encoding="utf-8")
        text = text.replace('host = "127.0.0.1"', 'host = "0.0.0.0"').replace(
            "idle_timeout_minutes = 30", "idle_timeout_minutes = 5").replace(
            "exclusive = true", "exclusive = false\nsingle_device = true")
        home.config_file.write_text(text, encoding="utf-8")
        ManagedInit(capabilities()).write(home, Selection("cpu"), None)
        config = _load(home)
        assert (config.server.host, config.server.port) == ("0.0.0.0", 18741)
        assert config.server.idle_timeout_minutes == 5
        assert (config.devices.exclusive, config.devices.single_device) == (False, True)
        assert config.models == ()

    def test_without_keep_the_preset_wins(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, 18741)
        ManagedInit(capabilities()).write(home, TEXT, None, keep=False)
        assert _load(home).server.port != 18741

    def test_shared_is_a_server_whose_models_take_turns_on_one_device(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None, shared=True)
        config = _load(home)
        assert (config.devices.exclusive, config.devices.single_device) == (False, True)
        assert config.managed.shared
        # Kept by a later init that does not say.
        ManagedInit(capabilities()).write(home, Selection("cpu"), None)
        assert _load(home).managed.shared

    def test_a_model_of_the_wrong_kind_is_refused(self, tmp_path):
        with pytest.raises(ConfigError, match="is a stt model, not a text model"):
            ManagedInit(capabilities()).write(ManagedHome(tmp_path),
                                              Selection("cpu", "whisper-small.en"), None)

    def test_a_0_3_config_reads_its_mode_from_the_probe_and_its_model(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.config_file.write_text(f"""
[devices]
probe = "vulkan"

[[models]]
id = "{MODEL}"
kind = "text"
engine = "llamacpp"
port = 8742
[models.options]
model = "m.gguf"
""", encoding="utf-8")
        assert home.mode() == "gpu" and home.selection() is None
        assert ManagedInit(capabilities()).selection_of(home) == Selection("gpu", MODEL)
