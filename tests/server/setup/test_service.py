"""The setup API's service: what it refuses, and the job that fetches, applies and loads."""

from __future__ import annotations

import asyncio
import threading

import pytest

from omnia_infer.config import (
    AppConfig,
    ConfigError,
    DevicesConfig,
    ManagedConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)
from omnia_infer.devices import CRuntime, Device, DeviceProbe, Host, Reason, Support
from omnia_infer.managed import (
    Capabilities,
    DiskSpace,
    FetchError,
    LlamaCppBuilds,
    ManagedHome,
    ModelCatalog,
    Selection,
)
from omnia_infer.managed.init import TomlWriter
from omnia_infer.server.serving.gateway import DrainTimeout
from omnia_infer.server.setup import JobState, SetupRefused, SetupService
from tests.helpers import until

TEXT = "qwen3-1.7b-q4_k_m"
STT = "whisper-small.en"


def _probe(name, answer):
    return type(f"Fake{name.title()}Probe", (DeviceProbe,), {
        "registry_name": name, "priority": 90 if name == "cpu" else 10,
        "available": classmethod(lambda cls: True),
        "support": classmethod(lambda cls, host: answer),
        "list_devices": lambda self: [Device(name, 0, name, 16384)],
    })


def _capabilities(gpu=None, speech=True):
    probes = [_probe("cpu", Support.ready("cpu"))]
    if gpu is not None:
        probes.append(_probe("nvidia", gpu))
    builds = LlamaCppBuilds()
    host = Host("windows", "x86_64", builds.cuda_needed("windows", "x86_64"))
    return Capabilities(probes, ModelCatalog(), builds, host=host, speech=speech)


def _on_old_linux(binary=None):
    """A Linux GPU server on Ubuntu 22.04, older than the prebuilt CUDA build needs."""
    builds = LlamaCppBuilds()
    host = Host("linux", "x86_64", builds.cuda_needed("linux", "x86_64"),
                runtime=CRuntime((2, 35), (3, 4, 30)))
    return Capabilities([_probe("cpu", Support.ready("cpu")),
                         _probe("nvidia", Support.ready("cuda"))], ModelCatalog(), builds,
                        host=host, speech=True, llamacpp_binary=binary)


class FakeInstaller:
    """Fetches nothing; reports progress, and can be told to fail or to wait."""

    def __init__(self, *, missing=True, fail=None, free=10**12):
        from omnia_infer.managed import CudaLibsPins

        self.host = Host("windows", "x86_64")
        self.cuda_libs = CudaLibsPins()
        self.missing = missing
        self.fail = fail
        self.fetched: list[str] = []
        self.gate = threading.Event()
        self.gate.set()
        self.disk = DiskSpace(lambda path: free)

    def build(self, backend):
        return LlamaCppBuilds().find(Host("windows", "x86_64"), backend)

    def engine_bytes(self, backend):
        return 3000 if self.missing else 0

    def model_bytes(self, model_id):
        return 1000 if self.missing else 0

    def gpu_libs_pin(self):
        return self.cuda_libs.find(self.host)

    def gpu_libs_bytes(self):
        return 6000 if self.missing else 0

    def gpu_libs(self, progress):
        return self._fetch("CUDA libraries", progress)

    def engine(self, backend, progress):
        return self._fetch(f"llama.cpp {backend}", progress)

    def model(self, model_id, progress):
        return self._fetch(model_id, progress)

    def _fetch(self, name, progress):
        tick = progress(name)
        tick(500, 1000)
        self.gate.wait(5)
        tick(1000, 1000)  # raises SetupCancelled once the job is cancelled
        if self.fail == name:
            raise FetchError(f"{name}: the server answered 404")
        self.fetched.append(name)


class FakeInit:
    """Records the selections it is asked to write, and writes a config that serves them."""

    def __init__(self, capabilities, *, fail=False):
        self.capabilities = capabilities
        self.fail = fail
        self.written = []

    def write(self, home, selection, port, *, keep=True):
        if self.fail:
            raise ConfigError("the result would not load")
        self.written.append((selection, port, keep))
        models = "".join(f"""
[[models]]
id = "{model_id}"
kind = "{kind}"
engine = "llamacpp"
port = {9100 + i}
[models.options]
model = "m.gguf"
""" for i, (kind, model_id) in enumerate(
            (kind, choice.model) for kind, choice in selection.choices))
        home.root.mkdir(parents=True, exist_ok=True)
        home.config_file.write_text(TomlWriter.render(
            {"devices": {"probe": "cpu"}, "managed": selection.managed().to_dict()}, "fake")
            + models, encoding="utf-8")
        return home.config_file


class FakeEngine:
    def __init__(self):
        self.running = False


class FakeManager:
    def __init__(self, config, *, starts=True, slow=0, on_gpu=None):
        self.engines = {m.id: FakeEngine() for m in config.models}
        self.warm_failures = {}
        self.warmed = []
        self.starts = starts
        self.slow = slow
        self._on_gpu = on_gpu or {}

    def on_gpu(self):
        return dict(self._on_gpu)

    def warm(self, kinds):
        self.warmed.append(kinds)
        for engine_id, engine in self.engines.items():
            if self.starts:
                engine.running = True
            else:
                self.warm_failures[engine_id] = "exited with code 1 during startup"
        return sorted(self.engines)

    def status(self):
        """Each model running once its process is up, but still starting for ``slow`` polls."""
        out = {engine_id: {"running": engine.running, "starting": self.slow > 0}
               for engine_id, engine in self.engines.items()}
        self.slow -= 1
        return out


class FakeGateway:
    def __init__(self, config, *, starts=True, drain=False, slow=0):
        self.config = config
        self.mode = "cpu"
        self.manager = FakeManager(config)
        self.starts = starts
        self.slow = slow
        self.drain = drain
        self.swapped = []

    async def reconfigure(self, config):
        if self.drain:
            raise DrainTimeout("1 request(s) still in flight after 300s; nothing was changed")
        self.config = config
        self.manager = FakeManager(config, starts=self.starts, slow=self.slow)
        self.swapped.append(config)


def _managed(tmp_path, mode="cpu", text="", stt=(), managed=None):
    return AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(probe="cpu"),
                     (), home=tmp_path,
                     managed=managed or ManagedConfig.of_mode(mode, text, tuple(stt)))


@pytest.fixture
def make(tmp_path, monkeypatch):
    import omnia_infer.server.setup.runner as runner_module

    monkeypatch.setattr(runner_module, "_LOAD_POLL_SECONDS", 0.01)

    def build(*, config=None, capabilities=None, installer=None, init_fail=False, **gateway):
        capabilities = capabilities or _capabilities()
        installer = installer or FakeInstaller()
        inits = []

        def init(caps):
            inits.append(FakeInit(caps, fail=init_fail))
            return inits[-1]

        service = SetupService(FakeGateway(config or _managed(tmp_path), **gateway),
                               ManagedHome(tmp_path), lambda: capabilities, lambda: installer,
                               init)
        service.inits, service.installer = inits, installer
        return service
    return build


async def _refused(service, body):
    with pytest.raises(SetupRefused) as refused:
        await service.request(body)
    return refused.value


class TestRefusals:
    @pytest.mark.parametrize("body, code", [
        ({"mode": "gpu"}, "unsupported_mode"),
        ({"text": "nope"}, "unknown_model"),
        ({"text": STT}, "wrong_kind"),
        ({"stt": [TEXT]}, "wrong_kind"),
        ({"bogus": 1}, "bad_request"),
        ({"mode": "fast"}, "bad_request"),
        ({"stt": "whisper-small.en"}, "bad_request"),
        ({"load": "yes"}, "bad_request"),
        ([], "bad_request"),
    ])
    async def test_a_request_that_cannot_run_is_a_400_with_its_code(self, make, body, code):
        refused = await _refused(make(), body)
        assert (refused.code, refused.status) == (code, 400)

    async def test_an_unsupported_mode_says_why(self, make):
        old = Support.refused(Reason.DRIVER_TOO_OLD, "NVIDIA driver supports CUDA 11.8")
        refused = await _refused(make(capabilities=_capabilities(gpu=old)), {"mode": "gpu"})
        assert "CUDA 11.8 [driver_too_old]" in str(refused)

    async def test_a_glibc_too_old_for_the_build_is_refused_before_any_download(self, make):
        """The GPU server on Ubuntu 22.04: the prebuilt CUDA build cannot load there, so the
        17 GB model is not downloaded only for its first start to fail."""
        service = make(capabilities=_on_old_linux())
        refused = await _refused(service, {"mode": "gpu", "text": TEXT, "stt": [STT]})
        assert (refused.code, refused.status) == ("engine_unusable", 400)
        assert "glibc 2.35" in str(refused) and "[glibc_too_old]" in str(refused)
        assert service.installer.fetched == [] and service.job.state == JobState.IDLE

    async def test_an_operators_server_that_is_gone_is_engine_unusable(self, make, tmp_path):
        service = make(capabilities=_on_old_linux(binary=str(tmp_path / "gone")))
        refused = await _refused(service, {"mode": "gpu", "text": TEXT})
        assert (refused.code, refused.status) == ("engine_unusable", 400)
        assert "does not exist" in str(refused)

    async def test_speech_without_its_engine_is_engine_missing(self, make):
        refused = await _refused(make(capabilities=_capabilities(speech=False)), {"stt": [STT]})
        assert refused.code == "engine_missing" and "stt" in str(refused)

    async def test_a_hand_config_is_not_managed(self, make, tmp_path):
        hand = AppConfig(ServerConfig(), PathsConfig.under(tmp_path), DevicesConfig(),
                         (ModelSpec("m", "text", "llamacpp", 9001, options={"model": "m"}),))
        refused = await _refused(make(config=hand), {"text": TEXT})
        assert (refused.code, refused.status) == ("not_managed", 409)

    async def test_a_second_setup_while_one_runs_is_busy(self, make):
        service = make()
        service.installer.gate.clear()
        await service.request({"text": TEXT})
        refused = await _refused(service, {"text": TEXT})
        assert (refused.code, refused.status) == ("busy", 409)
        service.installer.gate.set()
        await service.wait()

    async def test_no_room_on_the_disk_is_a_507_before_any_download(self, make):
        service = make(installer=FakeInstaller(free=10))
        refused = await _refused(service, {"text": TEXT, "stt": [STT]})
        assert (refused.code, refused.status) == ("disk_full", 507)
        assert "not enough disk space: need" in str(refused)
        assert service.installer.fetched == [] and service.job.state == JobState.IDLE


class TestTheJob:
    async def test_it_fetches_applies_and_loads_in_order(self, make):
        service = make()
        status = await service.request({"text": TEXT, "stt": [STT]})
        assert status["job"]["state"] == JobState.FETCHING
        await service.wait()
        assert service.installer.fetched == ["llama.cpp cpu", TEXT, STT]
        [init] = service.inits
        [(selection, port, keep)] = init.written
        assert selection == Selection.of_mode("cpu", TEXT, (STT,))
        assert port is None and keep is True
        assert service.gateway.config.managed.text == ModelChoice(TEXT, "cpu")
        assert service.gateway.manager.warmed == [["stt", "text"]]
        job = service.status()["job"]
        assert (job["state"], job["percent"], job["error_code"]) == ("done", 100, "")
        selection = service.status()["selection"]
        assert (selection["mode"], selection["text"], selection["stt"]) == ("cpu", TEXT, [STT])
        assert selection["choices"]["text"] == {"model": TEXT, "mode": "cpu", "runs_on": "cpu",
                                                "viable": True}
        assert service.status()["job"]["request"]["choices"]["stt"] == [
            {"model": STT, "mode": "cpu"}]

    async def test_speech_in_gpu_mode_on_cuda_fetches_the_cuda_libraries_first(self, make,
                                                                               tmp_path):
        service = make(capabilities=_capabilities(gpu=Support.ready("cuda")))
        await service.request({"mode": "gpu", "stt": [STT]})
        await service.wait()
        assert service.installer.fetched == ["CUDA libraries", STT]
        assert service.job.state == JobState.DONE

    async def test_an_operators_server_is_used_and_no_build_is_fetched(self, make, tmp_path):
        server = tmp_path / "llama-server"
        server.write_bytes(b"\x7fELF ggml_cuda_init")
        server.chmod(0o755)
        service = make(capabilities=_on_old_linux(binary=str(server)))
        await service.request({"mode": "gpu", "text": TEXT})
        await service.wait()
        assert service.installer.fetched == [TEXT]
        assert service.job.state == JobState.DONE

    async def test_text_alone_on_cuda_needs_no_speech_libraries(self, make):
        service = make(capabilities=_capabilities(gpu=Support.ready("cuda")))
        await service.request({"mode": "gpu", "text": TEXT})
        await service.wait()
        assert service.installer.fetched == ["llama.cpp cuda", TEXT]

    async def test_what_is_here_is_not_fetched_and_an_omitted_key_is_kept(self, make, tmp_path):
        service = make(config=_managed(tmp_path, text=TEXT), installer=FakeInstaller(
            missing=False))
        status = await service.request({"stt": [STT]})
        assert status["job"]["state"] == JobState.APPLYING and status["job"]["percent"] == -1
        await service.wait()
        assert service.installer.fetched == []
        assert service.gateway.config.managed.text == ModelChoice(TEXT, "cpu")

    async def test_an_empty_text_or_list_clears_it_and_load_false_starts_nothing(self, make,
                                                                                 tmp_path):
        service = make(config=_managed(tmp_path, text=TEXT, stt=[STT]))
        await service.request({"text": "", "stt": [], "load": False})
        await service.wait()
        assert service.gateway.config.models == ()
        assert service.gateway.manager.warmed == []
        assert service.job.state == JobState.DONE

    async def test_progress_is_reported_while_it_downloads(self, make):
        service = make()
        service.installer.gate.clear()
        await service.request({"stt": [STT]})
        await until(lambda: service.job.done == 500)
        job = service.status()["job"]
        assert (job["step"], job["name"], job["done"], job["total"]) == ("model", STT, 500, 1000)
        assert job["percent"] == 50
        service.installer.gate.set()
        await service.wait()

    async def test_a_cancel_ends_the_download_and_keeps_the_config(self, make):
        service = make()
        service.installer.gate.clear()
        await service.request({"text": TEXT})
        await until(lambda: service.job.done == 500)
        assert service.cancel()["job"]["state"] == JobState.FETCHING
        service.installer.gate.set()
        await service.wait()
        assert (service.job.state, service.job.error_code) == ("cancelled", "cancelled")
        assert service.inits == [] or service.inits[0].written == []
        assert service.gateway.swapped == []

    async def test_a_cancel_once_the_downloads_are_done_is_too_late(self, make):
        """Past the downloads the config is being swapped in: a 200 there would be a lie."""
        service = make(slow=10_000)
        await service.request({"text": TEXT})
        await until(lambda: service.job.state == JobState.LOADING)
        with pytest.raises(SetupRefused) as refused:
            service.cancel()
        assert (refused.value.code, refused.value.status) == ("too_late", 409)
        service.gateway.manager.slow = 0
        await service.wait()
        assert service.job.state == JobState.DONE

    async def test_the_server_stopping_ends_the_job_and_leaves_it_not_busy(self, make):
        service = make(slow=10_000)
        await service.request({"text": TEXT})
        await until(lambda: service.job.state == JobState.LOADING)
        await service.shutdown()
        assert (service.job.state, service.job.error_code) == ("cancelled", "cancelled")
        assert not service.job.running

    async def test_the_server_stopping_mid_download_swaps_nothing_in(self, make):
        service = make()
        service.installer.gate.clear()
        await service.request({"text": TEXT})
        await until(lambda: service.job.done == 500)
        stopping = asyncio.create_task(service.shutdown())
        service.installer.gate.set()
        await stopping
        assert service.job.state == "cancelled" and service.gateway.swapped == []

    async def test_a_machine_with_nothing_pinned_is_unavailable_not_a_500(self, make):
        installer = FakeInstaller()

        def no_build(backend):
            raise FetchError("no llama.cpp cpu build is pinned for linux on riscv64")

        installer.engine_bytes = no_build
        refused = await _refused(make(installer=installer), {"text": TEXT})
        assert (refused.code, refused.status) == ("unavailable", 400)
        assert "riscv64" in str(refused)

    async def test_a_disk_error_while_writing_the_config_is_apply_failed(self, make):
        service = make()

        def broken(selection):
            raise OSError(30, "Read-only file system")

        service.runner._apply = broken
        await service.request({"text": TEXT})
        await service.wait()
        assert (service.job.state, service.job.error_code) == ("failed", "apply_failed")

    async def test_cancelling_with_nothing_running_is_a_409(self, make):
        with pytest.raises(SetupRefused) as refused:
            make().cancel()
        assert (refused.value.code, refused.value.status) == ("no_job", 409)

    async def test_a_failed_fetch_keeps_the_config(self, make):
        service = make(installer=FakeInstaller(fail=STT))
        await service.request({"text": TEXT, "stt": [STT]})
        await service.wait()
        assert (service.job.state, service.job.error_code) == ("failed", "fetch_failed")
        assert "404" in service.job.error and service.gateway.swapped == []

    @pytest.mark.parametrize("make_kwargs, code", [
        ({"init_fail": True}, "apply_failed"),
        ({"drain": True}, "drain_timeout"),
        ({"starts": False}, "load_failed"),
    ])
    async def test_each_later_failure_has_its_code(self, make, make_kwargs, code):
        service = make(**make_kwargs)
        await service.request({"text": TEXT})
        await service.wait()
        assert (service.job.state, service.job.error_code) == ("failed", code)
        assert service.job.error

    async def test_a_swap_that_does_not_happen_puts_the_config_file_back(self, make, tmp_path):
        """A drain that runs out leaves the old models served: the file must say so too, or a
        restart would bring up what the API reported as not applied."""
        before = "# the setup being served\n"
        (tmp_path / "config.toml").write_text(before, encoding="utf-8")
        service = make(drain=True)
        await service.request({"text": TEXT})
        await service.wait()
        assert service.job.error_code == "drain_timeout"
        assert (tmp_path / "config.toml").read_text(encoding="utf-8") == before
        assert not list(tmp_path.glob("config.toml.*"))

    async def test_a_swap_that_does_not_happen_on_a_new_home_leaves_no_config(self, make,
                                                                               tmp_path):
        service = make(drain=True)
        await service.request({"text": TEXT})
        await service.wait()
        assert not (tmp_path / "config.toml").exists()

    async def test_a_model_still_starting_is_waited_for(self, make):
        """Its process is up before it answers: the job is done only once it does."""
        service = make(slow=5)
        await service.request({"text": TEXT})
        await service.wait()
        assert service.job.state == JobState.DONE and service.gateway.manager.slow < 0

    async def test_a_model_that_does_not_start_is_named(self, make):
        service = make(starts=False)
        await service.request({"text": TEXT})
        await service.wait()
        assert service.job.error == (f"{TEXT} did not start: exited with code 1 during "
                                     "startup")


class TestEachModelInItsOwnMode:
    """0.5's form: the text model on the GPU and speech on the CPU, or the other way round."""

    async def test_text_on_the_gpu_speech_on_the_cpu_fetches_the_gpu_build_alone(self, make):
        service = make(capabilities=_capabilities(gpu=Support.ready("cuda")))
        await service.request({"text": {"model": TEXT, "mode": "gpu"},
                               "stt": [{"model": STT, "mode": "cpu"}]})
        await service.wait()
        assert service.installer.fetched == ["llama.cpp cuda", TEXT, STT]  # no CUDA libraries
        [(selection, _port, _keep)] = service.inits[0].written
        assert selection.text == ModelChoice(TEXT, "gpu")
        assert selection.stt == (ModelChoice(STT, "cpu"),)
        assert service.job.request["choices"] == {"text": {"model": TEXT, "mode": "gpu"},
                                                  "stt": [{"model": STT, "mode": "cpu"}]}
        assert service.job.state == JobState.DONE

    async def test_text_on_the_cpu_speech_on_cuda_fetches_the_cpu_build_and_the_libraries(
            self, make):
        service = make(capabilities=_capabilities(gpu=Support.ready("cuda")))
        await service.request({"text": {"model": TEXT, "mode": "cpu"},
                               "stt": [{"model": STT, "mode": "gpu"}]})
        await service.wait()
        assert service.installer.fetched == ["llama.cpp cpu", "CUDA libraries", TEXT, STT]

    async def test_an_unsupported_mode_is_refused_naming_its_kind(self, make):
        refused = await _refused(make(), {"text": {"model": TEXT, "mode": "cpu"},
                                          "stt": [{"model": STT, "mode": "gpu"}]})
        assert (refused.code, refused.status) == ("unsupported_mode", 400)
        assert str(refused).startswith("the stt model's gpu mode cannot run here")

    async def test_a_glibc_too_old_for_the_gpu_text_model_leaves_the_cpu_one_possible(self,
                                                                                    make):
        service = make(capabilities=_on_old_linux())
        refused = await _refused(service, {"text": {"model": TEXT, "mode": "gpu"}})
        assert refused.code == "engine_unusable" and "the text model's gpu mode" in str(refused)
        await service.request({"text": {"model": TEXT, "mode": "cpu"},
                               "stt": [{"model": STT, "mode": "cpu"}]})
        await service.wait()
        assert service.job.state == JobState.DONE

    async def test_the_selection_reports_where_each_model_runs(self, make, tmp_path):
        managed = ManagedConfig(ModelChoice(TEXT, "gpu"), (ModelChoice(STT, "cpu"),))
        service = make(config=_managed(tmp_path, managed=managed))
        service.gateway.manager = FakeManager(service.gateway.config,
                                              on_gpu={TEXT: True, STT: False})
        selection = service.status()["selection"]
        assert (selection["mode"], selection["text"], selection["stt"]) == ("gpu", TEXT, [STT])
        assert selection["choices"]["text"]["runs_on"] == "gpu"
        assert selection["choices"]["stt"][0]["runs_on"] == "cpu"
        assert selection["on_gpu"] == [TEXT]


async def test_a_job_runs_its_downloads_off_the_event_loop(make):
    """A download blocking the loop would stall every request while it runs."""
    service = make()
    service.installer.gate.clear()
    await service.request({"text": TEXT})
    await asyncio.sleep(0.05)  # the loop is free: this returns
    assert service.job.running
    service.installer.gate.set()
    await service.wait()
