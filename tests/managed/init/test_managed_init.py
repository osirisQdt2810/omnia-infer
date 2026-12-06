"""``init``: a managed home's config from a packaged preset, valid as ``serve`` validates it."""

from __future__ import annotations

import pytest

from omnia_infer.config import AppConfig, ConfigError, ModelChoice
from omnia_infer.devices import CRuntime, Device, DeviceProbe, Host, Reason, Support
from omnia_infer.engines import ENGINES
from omnia_infer.managed import Capabilities, LlamaCppBuilds, ManagedHome, ManagedInit, ModelCatalog
from omnia_infer.managed.init import Selection, TomlWriter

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
TEXT = Selection.of_mode("cpu", MODEL)
GPU = Selection.of_mode("gpu", MODEL)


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
        assert (spec.id, spec.engine, spec.required_mib) == (MODEL, "llamacpp", 2300)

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
        text = TomlWriter.render({"paths": {"state": path}}, "test")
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
        assert _load(home).models[0].required_mib == 2300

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
            ManagedInit(capabilities()).write(ManagedHome(tmp_path),
                                              Selection.of_mode("cpu", "nope"),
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
        ManagedInit(capabilities()).write(home, Selection.of_mode("cpu"), None)
        config = _load(home)
        assert config.models == () and config.managed.mode == ""
        assert (config.managed.text, config.managed.stt) == (None, ())
        assert home.mode() == "cpu" and home.selection() == config.managed

    def test_keep_preserves_what_an_operator_tuned(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, 18741)
        text = home.config_file.read_text(encoding="utf-8")
        text = text.replace('host = "127.0.0.1"', 'host = "0.0.0.0"').replace(
            "idle_timeout_minutes = 30", "idle_timeout_minutes = 5").replace(
            "exclusive = true", "exclusive = false\nsingle_device = true")
        home.config_file.write_text(text, encoding="utf-8")
        ManagedInit(capabilities()).write(home, Selection.of_mode("cpu"), None)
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
        ManagedInit(capabilities()).write(home, Selection.of_mode("cpu"), None)
        assert _load(home).managed.shared

    def test_a_model_of_the_wrong_kind_is_refused(self, tmp_path):
        with pytest.raises(ConfigError, match="is a stt model, not a text model"):
            ManagedInit(capabilities()).write(ManagedHome(tmp_path),
                                              Selection.of_mode("cpu", "whisper-small.en"), None)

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
        assert ManagedInit(capabilities()).selection_of(home) == Selection.of_mode("gpu", MODEL)


class TestSpeechModels:
    def test_a_speech_model_runs_its_own_engine_on_its_folder(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, Selection.of_mode("cpu", MODEL,
                                                                  ("whisper-small.en",)),
                                          None)
        config = _load(home)
        text, speech = config.models
        assert (speech.kind, speech.engine, speech.required_mib) == ("stt", "faster_whisper", 900)
        assert speech.options["model"] == str(
            home.model_path(ModelCatalog().get("whisper-small.en")))
        assert speech.options["compute_type"] == "int8"
        assert len({config.server.port, text.port, speech.port}) == 3
        assert config.managed.stt == (ModelChoice("whisper-small.en", "cpu"),)

    def test_on_cuda_it_takes_the_gpu_figure_and_the_fetched_libraries(self, tmp_path):
        from omnia_infer.managed.pins import CudaLibsPins

        home = ManagedHome(tmp_path)
        caps = capabilities(gpu=Support.ready("cuda"))
        libs = CudaLibsPins().find(caps.host)
        home.cuda_libs_dir(libs).mkdir(parents=True)
        ManagedInit(caps).write(home, Selection.of_mode("gpu", stt=("whisper-small.en",)), None)
        [speech] = _load(home).models
        assert speech.required_mib == 1400 and speech.options["compute_type"] == "auto"
        assert speech.options["cuda_libs"] == str(home.cuda_libs_dir(libs))

    def test_on_metal_it_runs_on_the_cpu(self, tmp_path):
        home = ManagedHome(tmp_path)
        caps = capabilities("macos", "arm64", gpu=Support.ready("metal"))
        ManagedInit(caps).write(home, Selection.of_mode("gpu", stt=("whisper-large-v3",)), None)
        [speech] = _load(home).models
        assert speech.options["compute_type"] == "int8" and speech.required_mib == 3800
        assert "cuda_libs" not in speech.options

    def test_a_text_model_given_as_speech_is_refused(self, tmp_path):
        with pytest.raises(ConfigError, match="is a text model, not a stt model"):
            ManagedInit(capabilities()).write(ManagedHome(tmp_path),
                                              Selection.of_mode("cpu", stt=(MODEL,)), None)


def test_a_linux_cuda_build_puts_its_runtime_on_the_library_path(tmp_path):
    home = ManagedHome(tmp_path)
    caps = capabilities("linux", "x86_64", gpu=Support.ready("cuda"))
    ManagedInit(caps).write(home, GPU, None)
    [text] = _load(home).models
    build = LlamaCppBuilds().find(Host("linux", "x86_64"), "cuda")
    assert text.options["library_path"] == [str(home.build_dir(build) / build.library_dirs[0])]
    assert _load(home).devices.probe == "nvidia"


class TestTheOperatorsLlamaServer:
    """``init --llamacpp-binary``: every llama.cpp model on the operator's own server."""

    @staticmethod
    def _server(tmp_path):
        server = tmp_path / "bin" / "llama-server"
        server.parent.mkdir(parents=True)
        server.write_bytes(b"\x7fELF ggml_cuda_init")
        server.chmod(0o755)
        return server

    @staticmethod
    def _caps(home, binary=None):
        builds = LlamaCppBuilds()
        probes = [_probe("cpu", Support.ready("cpu")), _probe("gpu", Support.ready("cuda"))]
        # Ubuntu 22.04: the prebuilt CUDA build could not load here.
        host = Host("linux", "x86_64", builds.cuda_needed("linux", "x86_64"),
                    runtime=CRuntime((2, 35), (3, 4, 30)))
        return Capabilities(probes, ModelCatalog(), builds, host=host, home=home, speech=True,
                            llamacpp_binary=binary)

    def test_it_is_written_and_every_text_model_runs_on_it(self, tmp_path):
        home, server = ManagedHome(tmp_path), self._server(tmp_path)
        ManagedInit(self._caps(home, str(server))).write(home, GPU, None)
        config = _load(home)
        [text] = config.models
        assert config.managed.llamacpp_binary == str(server)
        assert text.options["binary"] == str(server)
        assert "library_path" not in text.options  # its own build, its own libraries
        assert config.devices.probe == "nvidia"

    def test_every_later_write_keeps_it(self, tmp_path):
        """As PUT /setup rewrites the config: the capabilities read it from the home."""
        home, server = ManagedHome(tmp_path), self._server(tmp_path)
        ManagedInit(self._caps(home, str(server))).write(home, GPU, None)
        ManagedInit(self._caps(home)).write(home, Selection.of_mode("gpu", MODEL,
                                                                    ("whisper-small.en",)),
                                            None)
        config = _load(home)
        assert config.managed.llamacpp_binary == str(server)
        assert config.models[0].options["binary"] == str(server)

    def test_an_empty_one_goes_back_to_the_prebuilt_build(self, tmp_path):
        home, server = ManagedHome(tmp_path), self._server(tmp_path)
        ManagedInit(self._caps(home, str(server))).write(home, Selection.of_mode("cpu", MODEL),
                                                         None)
        ManagedInit(self._caps(home, "")).write(home, Selection.of_mode("cpu", MODEL), None)
        config = _load(home)
        assert config.managed.llamacpp_binary == ""
        assert "llamacpp_binary" not in home.config_file.read_text(encoding="utf-8")
        assert config.models[0].options["binary"] == str(home.binary(
            LlamaCppBuilds().find(Host("linux", "x86_64"), "cpu")))

    def test_without_it_gpu_mode_is_refused_on_that_glibc(self, tmp_path):
        home = ManagedHome(tmp_path)
        with pytest.raises(ConfigError, match=r"glibc 2\.35.*\[glibc_too_old\]"):
            ManagedInit(self._caps(home)).write(home, GPU, None)
        assert not home.config_file.exists()


TURBO = "whisper-large-v3-turbo"
GEMMA = "gemma-4-26b-a4b-it"


def _mixed(text_mode, stt_mode, text=GEMMA, stt=TURBO):
    return Selection(ModelChoice(text, text_mode), (ModelChoice(stt, stt_mode),))


class TestEachModelInItsOwnMode:
    """0.5: the maintainer's example, the text model on the GPU and speech on the CPU."""

    def test_text_on_the_gpu_and_speech_on_the_cpu(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities("linux", "x86_64", gpu=Support.ready("cuda"))).write(
            home, _mixed("gpu", "cpu"), None)
        config = _load(home)
        text, speech = config.models
        assert config.devices.probe == "nvidia"
        assert (text.probe, text.options["gpu_layers"], text.required_mib) == ("", 999, 19000)
        assert (speech.probe, speech.options["compute_type"]) == ("cpu", "int8")
        assert speech.required_mib == 2000  # its CPU figure
        assert "cuda_libs" not in speech.options
        assert config.managed.text == ModelChoice(GEMMA, "gpu")
        assert config.managed.stt == (ModelChoice(TURBO, "cpu"),)

    def test_text_on_the_cpu_runs_the_cpu_build_beside_speech_on_the_gpu(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities("linux", "x86_64", gpu=Support.ready("cuda"))).write(
            home, _mixed("cpu", "gpu", text=MODEL), None)
        config = _load(home)
        text, speech = config.models
        cpu_build = LlamaCppBuilds().find(Host("linux", "x86_64"), "cpu")
        assert config.devices.probe == "nvidia"
        assert (text.probe, text.options["gpu_layers"]) == ("cpu", 0)
        assert text.options["binary"] == str(home.binary(cpu_build))
        assert "library_path" not in text.options
        assert (speech.probe, speech.options["compute_type"]) == ("", "auto")

    def test_every_model_on_the_cpu_is_the_cpu_probe_with_no_override(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities(gpu=Support.ready("cuda"))).write(
            home, _mixed("cpu", "cpu", text=MODEL, stt="whisper-small.en"), None)
        config = _load(home)
        assert config.devices.probe == "cpu" and {m.probe for m in config.models} == {""}

    def test_speech_in_gpu_mode_on_metal_stays_on_the_macs_one_device(self, tmp_path):
        """As 0.4 placed it: unified memory stays one pool. It computes on the CPU there
        (CTranslate2 has no Metal build), which the engine reports, so a GPU stop leaves it."""
        home = ManagedHome(tmp_path)
        caps = capabilities("macos", "arm64", gpu=Support.ready("metal"))
        ManagedInit(caps).write(home, _mixed("gpu", "gpu", text=MODEL,
                                             stt="whisper-small.en"), None)
        config = _load(home)
        text, speech = config.models
        assert config.devices.probe == "apple"
        assert (text.probe, speech.probe) == ("", "")
        assert speech.options["compute_type"] == "int8"

    def test_an_unsupported_mode_names_the_kind_it_was_chosen_for(self, tmp_path):
        home = ManagedHome(tmp_path)
        with pytest.raises(ConfigError, match="the stt model's gpu mode cannot run here"):
            ManagedInit(capabilities()).write(home, _mixed("cpu", "gpu", text=MODEL), None)
        assert not home.config_file.exists()

    def test_it_is_written_in_the_new_shape(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities("linux", "x86_64", gpu=Support.ready("cuda"))).write(
            home, _mixed("gpu", "cpu"), None)
        written = tomllib.loads(home.config_file.read_text(encoding="utf-8"))["managed"]
        assert written == {"shared": False, "selection": {
            "text": {"model": GEMMA, "mode": "gpu"},
            "stt": [{"model": TURBO, "mode": "cpu"}]}}

    def test_a_0_4_home_is_rewritten_in_the_new_shape_on_the_next_write(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.config_file.write_text('[devices]\nprobe = "cpu"\n\n[managed]\nmode = "cpu"\n'
                                    f'text = "{MODEL}"\nstt = ["whisper-small.en"]\n',
                                    encoding="utf-8")
        init = ManagedInit(capabilities())
        before = init.selection_of(home)
        assert before == Selection.of_mode("cpu", MODEL, ("whisper-small.en",))
        init.write(home, before, None)
        written = tomllib.loads(home.config_file.read_text(encoding="utf-8"))["managed"]
        assert written["selection"]["text"] == {"model": MODEL, "mode": "cpu"}
        assert "mode" not in written


class TestTheContextSize:
    def test_each_text_model_is_served_with_its_own(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        assert _load(home).models[0].options["ctx_size"] == 8192
        ManagedInit(capabilities(gpu=Support.ready("cuda"))).write(
            home, Selection.of_mode("gpu", GEMMA), None)
        [gemma] = _load(home).models
        assert gemma.options["ctx_size"] == 16384  # two slots of 8192
        assert gemma.options["extra_args"][:2] == ["-np", "2"]

    def test_one_an_operator_raised_by_hand_is_kept(self, tmp_path):
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        text = home.config_file.read_text(encoding="utf-8")
        home.config_file.write_text(text.replace("ctx_size = 8192", "ctx_size = 32768"),
                                    encoding="utf-8")
        ManagedInit(capabilities()).write(home, TEXT, None)
        assert _load(home).models[0].options["ctx_size"] == 32768
        ManagedInit(capabilities()).write(home, TEXT, None, keep=False)
        assert _load(home).models[0].options["ctx_size"] == 8192

    def test_one_smaller_than_the_pins_is_raised_to_it(self, tmp_path):
        """A home 0.4 wrote with 4096: the next write gives the model its 8192."""
        home = ManagedHome(tmp_path)
        ManagedInit(capabilities()).write(home, TEXT, None)
        text = home.config_file.read_text(encoding="utf-8")
        home.config_file.write_text(text.replace("ctx_size = 8192", "ctx_size = 4096"),
                                    encoding="utf-8")
        ManagedInit(capabilities()).write(home, TEXT, None)
        assert _load(home).models[0].options["ctx_size"] == 8192
