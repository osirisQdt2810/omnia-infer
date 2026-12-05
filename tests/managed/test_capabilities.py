"""The capability report, from fake probes standing for each kind of machine."""

from __future__ import annotations

import pytest

from omnia_infer.config import AppConfig, DevicesConfig, ModelSpec, PathsConfig, ServerConfig
from omnia_infer.devices import Device, DeviceProbe, Host, Reason, Support
from omnia_infer.managed import (
    Capabilities,
    LlamaCppBuilds,
    ManagedHome,
    ModeFit,
    ModelCatalog,
    ModelPin,
    PinnedAsset,
)

GIB = 1024


def probe(name, priority, answer, memory=0, available=True):
    """A probe class called ``name`` answering ``answer``, with one device of ``memory`` MiB."""
    return type(f"Fake{name.title()}Probe", (DeviceProbe,), {
        "registry_name": name, "priority": priority,
        "available": classmethod(lambda cls: available),
        "support": classmethod(lambda cls, host: answer),
        "list_devices": lambda self: [Device(backend=name, index=0, name=name,
                                             memory_total_mib=memory)],
    })


def cpu(ram=16 * GIB):
    return probe("cpu", 90, Support.ready("cpu"), ram)


def nothing(name, priority):
    return probe(name, priority, Support.absent())


OLD_DRIVER = Support.refused(Reason.DRIVER_TOO_OLD,
                             "NVIDIA driver supports CUDA 11.8; 12.4 or newer is needed")


def capabilities(system, arch, *probes, home=None, speech=True):
    builds = LlamaCppBuilds()
    host = Host(system, arch, cuda_needed=builds.cuda_needed(system, arch))
    return Capabilities(list(probes), ModelCatalog(), builds, host=host, home=home,
                        speech=speech)


def report(system, arch, *probes, home=None, mode="", speech=True, **asked):
    return capabilities(system, arch, *probes, home=home, speech=speech).report(
        current_mode=mode, **asked)


class TestTheGpuMode:
    def test_apple_silicon_runs_metal(self):
        out = report("macos", "arm64", cpu(), probe("apple", 30, Support.ready("metal"), 16 * GIB))
        assert out["modes"]["gpu"]["supported"] and out["modes"]["gpu"]["backend"] == "metal"

    def test_windows_without_nvidia_or_vulkan_has_no_gpu(self):
        out = report("windows", "x86_64", cpu(), nothing("nvidia", 10), nothing("vulkan", 95))
        gpu = out["modes"]["gpu"]
        assert (gpu["supported"], gpu["reason_code"]) == (False, Reason.NO_GPU)
        assert gpu["reason"] and out["detected"] == []

    def test_windows_with_an_old_driver_says_the_minimum(self):
        out = report("windows", "x86_64", cpu(), probe("nvidia", 10, OLD_DRIVER, 8 * GIB),
                     nothing("vulkan", 95))
        gpu = out["modes"]["gpu"]
        assert gpu["reason_code"] == Reason.DRIVER_TOO_OLD and "12.4 or newer" in gpu["reason"]
        assert out["recommended_models"]["gpu"] == []

    def test_an_old_driver_falls_back_to_vulkan_when_it_is_there(self):
        out = report("windows", "x86_64", cpu(), probe("nvidia", 10, OLD_DRIVER, 8 * GIB),
                     probe("vulkan", 95, Support.ready("vulkan")))
        assert out["modes"]["gpu"]["backend"] == "vulkan"
        assert out["detected"] == ["nvidia", "vulkan"]
        assert out["memory"]["vram_mib"] == 8 * GIB  # read through nvidia-smi

    def test_vulkan_only_runs_vulkan(self):
        out = report("windows", "x86_64", cpu(), nothing("nvidia", 10),
                     probe("vulkan", 95, Support.ready("vulkan")))
        assert out["modes"]["gpu"]["backend"] == "vulkan"

    def test_linux_with_rocm_and_vulkan_runs_vulkan_and_reports_rocm(self):
        rocm = Support.refused(Reason.VULKAN_MISSING, "AMD GPUs run through Vulkan")
        out = report("linux", "x86_64", cpu(), probe("rocm", 20, rocm, 16 * GIB),
                     probe("vulkan", 95, Support.ready("vulkan")))
        assert out["modes"]["gpu"]["backend"] == "vulkan" and "rocm" in out["detected"]

    def test_rocm_on_windows_is_an_unsupported_os(self):
        rocm = Support.refused(Reason.UNSUPPORTED_OS, "ROCm is not used on Windows")
        out = report("windows", "x86_64", cpu(), probe("rocm", 20, rocm),
                     nothing("vulkan", 95))
        assert out["modes"]["gpu"]["reason_code"] == Reason.UNSUPPORTED_OS

    def test_a_gpu_with_no_build_pinned_says_so(self):
        out = report("linux", "arm64", cpu(), probe("vulkan", 95, Support.ready("vulkan")))
        assert out["modes"]["gpu"]["reason_code"] == Reason.NO_BUILD

    def test_an_intel_mac_is_cpu_only(self):
        intel = Support.refused(Reason.UNSUPPORTED_HARDWARE, "Intel Macs have no GPU build")
        out = report("macos", "x86_64", cpu(),
                     probe("apple", 30, intel, 16 * GIB, available=False))
        assert out["modes"]["gpu"]["reason_code"] == Reason.UNSUPPORTED_HARDWARE
        assert out["modes"]["cpu"]["supported"]
        # Found to say why not, but its RAM is no GPU's memory.
        assert out["memory"]["vram_mib"] == 0


class TestTheCpuMode:
    def test_the_cpu_is_supported_wherever_a_build_is_pinned(self):
        for system, arch in [("windows", "x86_64"), ("linux", "x86_64"), ("macos", "arm64"),
                             ("macos", "x86_64")]:
            assert report(system, arch, cpu())["modes"]["cpu"]["supported"], (system, arch)

    def test_a_machine_with_no_pinned_build_is_told_why(self):
        state = report("linux", "riscv64", cpu())["modes"]["cpu"]
        assert (state["supported"], state["reason_code"]) == (False, Reason.NO_BUILD)
        assert "linux on riscv64" in state["reason"]


class TestTheRecommendedModels:
    def _recommended(self, models):
        return [m["id"] for m in models if m["recommended"]]

    def test_on_the_cpu_by_ram(self):
        roomy = report("windows", "x86_64", cpu(16 * GIB))["recommended_models"]["cpu"]
        assert self._recommended(roomy) == ["qwen3-1.7b-q4_k_m"]
        assert all(m["fits"] for m in roomy)

    def test_a_small_machine_is_told_what_does_not_fit(self):
        small = report("windows", "x86_64", cpu(4 * GIB))["recommended_models"]["cpu"]
        assert self._recommended(small) == ["qwen3-1.7b-q4_k_m"]
        assert {m["id"]: m["fits"] for m in small} == {
            "qwen3-1.7b-q4_k_m": True, "qwen3-4b-instruct-2507-q4_k_m": False}

    def test_on_the_gpu_by_its_memory(self):
        big = report("windows", "x86_64", cpu(), probe("nvidia", 10, Support.ready("cuda"),
                                                       12 * GIB))
        assert self._recommended(big["recommended_models"]["gpu"]) == [
            "qwen3-4b-instruct-2507-q4_k_m"]
        small = report("windows", "x86_64", cpu(), probe("nvidia", 10, Support.ready("cuda"),
                                                         4 * GIB))
        assert self._recommended(small["recommended_models"]["gpu"]) == ["qwen3-1.7b-q4_k_m"]

    def test_a_gpu_whose_memory_is_unknown_gets_the_smallest(self):
        out = report("windows", "x86_64", cpu(), probe("vulkan", 95, Support.ready("vulkan")))
        gpu = out["recommended_models"]["gpu"]
        assert self._recommended(gpu) == ["qwen3-1.7b-q4_k_m"]
        assert all(m["fits"] is None for m in gpu)

    def test_each_entry_says_its_size_and_needs(self):
        [entry, _] = report("windows", "x86_64", cpu())["recommended_models"]["cpu"]
        assert entry == {"id": "qwen3-1.7b-q4_k_m", "size_mb": 1107, "needs_mib": 1700,
                         "fits": True, "licence": "Apache-2.0", "recommended": True}


#: A model small enough to "fetch" in a test.
TINY = ModelPin(id="tiny", kind="text", engine="llamacpp", licence="MIT",
                assets=(PinnedAsset("https://example.invalid/tiny.gguf", 4, "0" * 64),),
                fit={"cpu": ModeFit(100), "gpu": ModeFit(100)})


class TestTheHome:
    def _report(self, home):
        builds = LlamaCppBuilds()
        return Capabilities([cpu()], ModelCatalog([TINY], {("text", "cpu"): ("tiny",)}), builds,
                            host=Host("windows", "x86_64"), home=home,
                            speech=True).report(current_mode="cpu")

    def test_what_is_fetched_is_reported(self, tmp_path):
        home = ManagedHome(tmp_path)
        binary = home.binary(LlamaCppBuilds().find(Host("windows", "x86_64"), "cpu"))
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"")
        home.model_path(TINY).parent.mkdir(parents=True)
        home.model_path(TINY).write_bytes(b"gguf")
        out = self._report(home)
        assert out["modes"]["cpu"]["engine_ready"] and not out["managed"]
        assert out["models_present"] == ["tiny"] and out["current_mode"] == "cpu"

    def test_a_partial_download_is_not_present(self, tmp_path):
        home = ManagedHome(tmp_path)
        home.model_path(TINY).parent.mkdir(parents=True)
        home.model_path(TINY).write_bytes(b"gg")
        assert self._report(home)["models_present"] == []

    def test_without_a_home_nothing_is_ready(self):
        out = report("windows", "x86_64", cpu())
        assert not out["modes"]["cpu"]["engine_ready"] and out["models_present"] == []


def test_the_report_has_the_documented_shape():
    """0.3's keys, unchanged, and 0.4's added; ``control`` only for a token that asked."""
    out = report("windows", "x86_64", cpu(), nothing("nvidia", 10))
    assert set(out) == {"version", "managed", "os", "arch", "current_mode", "modes", "detected",
                        "memory", "recommended_models", "models_present", "kinds", "models",
                        "engines", "selection", "mode_error", "disk"}
    assert set(report("windows", "x86_64", cpu(), admin=True)) == set(out) | {"control"}
    assert set(out["modes"]["gpu"]) == {"supported", "backend", "engine_ready", "reason_code",
                                        "reason"}


@pytest.mark.parametrize("name", ["nvidia", "rocm", "apple", "vulkan", "cpu"])
def test_every_registered_probe_answers_for_this_machine(name):
    """Real probes, this machine: whatever it has, each answers without raising."""
    import omnia_infer.platforms  # noqa: F401
    from omnia_infer.devices import DEVICE_PROBES

    answer = DEVICE_PROBES.get(name).support(LlamaCppBuilds().host())
    assert isinstance(answer, Support)


CUDA = probe("nvidia", 10, Support.ready("cuda"), 12 * GIB)


def _entry(out, kind, mode, model_id):
    return next(e for e in out["models"][kind][mode] if e["id"] == model_id)


class TestTheModelsPerKindAndMode:
    @pytest.mark.parametrize("backend, gpu, runs_on", [
        ("cuda", CUDA, "gpu"),
        ("metal", probe("apple", 30, Support.ready("metal"), 32 * GIB), "cpu"),
        ("vulkan", probe("vulkan", 95, Support.ready("vulkan")), "cpu"),
    ])
    def test_speech_runs_on_the_gpu_only_through_cuda(self, backend, gpu, runs_on):
        system = "macos" if backend == "metal" else "windows"
        arch = "arm64" if backend == "metal" else "x86_64"
        out = report(system, arch, cpu(), gpu)
        assert {e["runs_on"] for e in out["models"]["stt"]["gpu"]} == {runs_on}
        assert {e["runs_on"] for e in out["models"]["text"]["gpu"]} == {"gpu"}
        assert out["engines"]["faster_whisper"]["gpu"] == ("cuda" if backend == "cuda" else "")

    def test_rocm_never_runs_speech_on_the_gpu(self):
        caps = capabilities("linux", "x86_64", cpu())
        pin = caps.catalog.get("whisper-small.en")
        assert caps._runs_on(pin.engine, "gpu", Support.ready("rocm")) == "cpu"
        assert caps._runs_on(pin.engine, "gpu", Support.ready("cuda")) == "gpu"
        assert caps._runs_on("llamacpp", "gpu", Support.ready("vulkan")) == "gpu"

    def test_speech_on_the_cpu_in_gpu_mode_is_judged_by_its_cpu_figures(self):
        """On a Mac, large-v3 runs on the CPU in GPU mode too: not recommended there either."""
        out = report("macos", "arm64", cpu(64 * GIB),
                     probe("apple", 30, Support.ready("metal"), 64 * GIB))
        large = _entry(out, "stt", "gpu", "whisper-large-v3")
        assert (large["runs_on"], large["viable"], large["recommended"]) == ("cpu", False, False)

    def test_speech_on_the_cpu_in_gpu_mode_follows_the_cpus_order(self):
        out = report("macos", "arm64", cpu(16 * GIB),
                     probe("apple", 30, Support.ready("metal"), 16 * GIB))
        gpu_mode = [e["id"] for e in out["models"]["stt"]["gpu"]]
        assert gpu_mode == [e["id"] for e in out["models"]["stt"]["cpu"]]
        assert _entry(out, "stt", "gpu", "whisper-small.en")["default"]

    def test_a_cuda_card_recommends_large_v3_beside_the_default_text_model(self):
        out = report("windows", "x86_64", cpu(32 * GIB), CUDA)
        assert _entry(out, "stt", "gpu", "whisper-large-v3")["recommended"]
        assert not _entry(out, "stt", "cpu", "whisper-large-v3")["recommended"]
        assert _entry(out, "text", "gpu", "gemma-4-26b-a4b-it")["fits"] is False

    def test_a_speech_engine_that_is_not_installed_recommends_no_speech_model(self):
        out = report("windows", "x86_64", cpu(), speech=False)
        assert out["engines"]["faster_whisper"]["installed"] is False
        assert not any(e["recommended"] for e in out["models"]["stt"]["cpu"])

    def test_an_unsupported_mode_lists_nothing(self):
        out = report("windows", "x86_64", cpu(), nothing("nvidia", 10))
        assert out["models"]["text"]["gpu"] == [] and out["models"]["stt"]["gpu"] == []
        assert out["kinds"] == ["text", "stt"]


class TestTheSelectionAndControl:
    def _served(self, tmp_path, managed=None, models=()):
        return AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="cpu"),
                         tuple(models), home=tmp_path, managed=managed)

    def test_a_managed_server_reports_its_choice_and_lets_an_admin_change_it(self, tmp_path):
        from omnia_infer.config import ManagedConfig

        served = self._served(tmp_path, ManagedConfig("cpu", "qwen3-1.7b-q4_k_m",
                                                      ("whisper-small.en",)))
        out = report("windows", "x86_64", cpu(), mode="cpu", admin=True, served=served)
        assert out["managed"] is True
        assert out["selection"] == {"mode": "cpu", "text": "qwen3-1.7b-q4_k_m",
                                    "stt": ["whisper-small.en"]}
        assert out["control"] == {"can_setup": True, "admin": True, "reason_code": "",
                                  "reason": ""}

    def test_a_token_that_is_not_admin_may_not(self, tmp_path):
        from omnia_infer.config import ManagedConfig

        served = self._served(tmp_path, ManagedConfig("cpu"))
        control = report("windows", "x86_64", cpu(), admin=False, served=served)["control"]
        assert (control["can_setup"], control["reason_code"]) == (False, "not_admin")
        assert control["reason"]

    def test_a_hand_config_reports_its_models_and_cannot_be_changed(self, tmp_path):
        served = self._served(tmp_path, models=[
            ModelSpec("gemma", "text", "llamacpp", 9001, options={"model": "g.gguf"}),
            ModelSpec("whisper", "stt", "faster_whisper", 9002, options={"model": "w"})])
        out = report("windows", "x86_64", cpu(), mode="cpu", admin=True, served=served)
        assert out["managed"] is False
        assert out["selection"] == {"mode": "cpu", "text": "gemma", "stt": ["whisper"]}
        assert out["control"]["reason_code"] == "not_managed"

    def test_the_cli_report_has_no_control_and_a_mode_error_is_passed_through(self):
        error = {"mode": "gpu", "reason_code": "probe_failed", "reason": "nvidia-smi failed"}
        out = report("windows", "x86_64", cpu(), mode_error=error)
        assert "control" not in out and out["mode_error"] == error

    def test_the_free_disk_is_reported_for_a_home(self, tmp_path):
        out = report("windows", "x86_64", cpu(), home=ManagedHome(tmp_path))
        assert out["disk"]["free_mib"] > 0
        assert report("windows", "x86_64", cpu())["disk"] == {"free_mib": None}


def test_the_cuda_libraries_are_ready_once_fetched_into_the_home(tmp_path):
    from omnia_infer.managed.pins import CudaLibsPins

    home = ManagedHome(tmp_path)
    out = report("windows", "x86_64", cpu(), CUDA, home=home)
    assert out["engines"]["faster_whisper"]["gpu_libs_ready"] is False
    home.cuda_libs_dir(CudaLibsPins().find(Host("windows", "x86_64"))).mkdir(parents=True)
    out = report("windows", "x86_64", cpu(), CUDA, home=home)
    assert out["engines"]["faster_whisper"]["gpu_libs_ready"] is True


def test_on_a_small_mac_speech_in_gpu_mode_shares_ram_with_the_text_model(tmp_path):
    """Unified memory: the text model on Metal and Whisper on the CPU draw from one pool."""
    from omnia_infer.config import ManagedConfig

    served = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="apple"),
                       (), home=tmp_path,
                       managed=ManagedConfig("gpu", "qwen3-4b-instruct-2507-q4_k_m"))
    out = report("macos", "arm64", cpu(8 * GIB),
                 probe("apple", 30, Support.ready("metal"), 8 * GIB), served=served)
    medium = _entry(out, "stt", "gpu", "whisper-medium.en")
    assert (medium["fits"], medium["recommended"]) == (False, False)  # 3300 + 2000 > 4096
    assert _entry(out, "stt", "gpu", "whisper-small.en")["fits"] is False  # 3300 + 900 > 4096
    assert _entry(out, "stt", "gpu", "whisper-base.en")["fits"] is True


def test_a_selected_gpu_text_model_is_not_counted_against_the_cpu_mode(tmp_path):
    from omnia_infer.config import ManagedConfig

    served = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="nvidia"),
                       (), home=tmp_path, managed=ManagedConfig("gpu", "gemma-4-26b-a4b-it"))
    out = report("windows", "x86_64", cpu(32 * GIB), probe("nvidia", 10, Support.ready("cuda"),
                                                           24 * GIB), served=served)
    assert _entry(out, "stt", "cpu", "whisper-small.en")["fits"] is True
