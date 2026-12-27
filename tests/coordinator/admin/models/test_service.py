"""``ModelLibraryService``: ``prepare`` runs only ``EnsureEngineStep`` (an ``EngineInstaller``),
never a fetcher; ``fetch`` refuses a model whose env is not prepared before any download; a
listing says per mode what is supported, installed and loaded (and where), and a use-only token
sees only what it can use; removing weights stops every mode first and says what it freed.
Since 1.1 a text mode says its speed here, and with a calibration a prepare (and a fetch, while
nothing was measured) ends by measuring its engine.

A model's env IS its engine's for a mode: preparing, updating or removing it does so for every
model on that engine (every Whisper size on faster_whisper)."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.admin.library import SpeedInfo
from omnia_infer.client.schemas.values import Kind, Mode, ModelRef
from omnia_infer.coordinator.admin.jobs import CalibrateStep, FetchWeightsStep, JobBoard
from omnia_infer.coordinator.admin.models.service import (
    CatalogLookup,
    EngineInstallation,
    ModelLibraryService,
    SpeedCalibration,
)
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.failures import ModelNotInstalled, ModelNotPrepared
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.models import (
    ModeFit,
    ModelCost,
    ModelSpec,
    ModelVariant,
    PinnedAsset,
)
from omnia_infer.library.catalog.offer import (
    AvailabilityResolver,
    BackendResolver,
    ModelOffer,
    SpeedEstimator,
)
from omnia_infer.library.install.model import ModelInstaller
from omnia_infer.library.install.state import CalibrationBook
from omnia_infer.library.install.state.engines import InstallRecord
from omnia_infer.library.install.state.models import ModelLibrary
from tests.fakes.asking import to_model
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, fake_probe, gpu, until


class FakeEngineInstaller:
    def __init__(self):
        self.calls = []

    def install(self, engine_name, plan, env, *, progress, cancelled):
        self.calls.append((engine_name, plan))
        progress(1, 1)


def _catalog():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([model])


def _service(tmp_path, engine_installer, model_installer=None, catalog=None, models_root=None,
             calibration=None):
    catalog = catalog or _catalog()
    resolver = BackendResolver()
    model_offer = ModelOffer(resolver)
    availability = AvailabilityResolver(
        resolver, speeds=calibration.estimator if calibration is not None else None)
    install_record = InstallRecord(tmp_path / "installed.json")
    model_library = ModelLibrary(tmp_path / "library.json")
    from omnia_infer.coordinator.admin.engines.service import EngineService
    from omnia_infer.coordinator.models.installed import InstalledModels
    from omnia_infer.coordinator.models.pool_factory import ReplicaPoolFactory
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.library.install import EngineUninstaller

    home = HomeLayout(tmp_path, models_root)
    model_manager = local_manager({"cpu": fake_probe([gpu(0, backend="cpu")], backend="cpu")})
    engine_service = EngineService(install_record, EngineUninstaller(), home.engines_dir,
                                   model_manager)
    job_board = JobBoard()
    catalog_lookup = CatalogLookup(catalog, model_offer, availability)
    engine_installation = EngineInstallation(engine_installer, install_record,
                                             model_installer or ModelInstaller(), "0.8.0")
    installed = InstalledModels(catalog, model_offer, availability, model_library, home,
                                engine_service, model_manager,
                                ReplicaPoolFactory(home, install_record, _env()), _env())
    return ModelLibraryService(catalog_lookup, engine_installation, model_library, home,
                               job_board, engine_service, model_manager, installed,
                               calibration=calibration)


def _env():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


def test_list_carries_each_models_family_and_size(tmp_path):
    def spec(model_id, size_label):
        return ModelSpec(id=model_id, kind=Kind.STT, name=model_id, licence="MIT",
                         family="Whisper", size_label=size_label,
                         variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                                fit={Mode.CPU: ModeFit(1)}),))

    catalog = ModelCatalog([spec("whisper-tiny", "tiny"), spec("whisper-base", "base")])
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=catalog).list(
        _env(), show_all=True)
    assert [(m.family, m.size_label) for m in listing.models] == [("Whisper", "tiny"),
                                                                  ("Whisper", "base")]


def test_list_carries_each_models_capabilities(tmp_path):
    def spec(model_id, capabilities):
        return ModelSpec(id=model_id, kind=Kind.STT, name=model_id, licence="MIT",
                         capabilities=capabilities,
                         variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                                fit={Mode.CPU: ModeFit(1)}),))

    catalog = ModelCatalog([spec("whisper-tiny", ("prompt", "word_timestamps")),
                            spec("sounds", ("phonemes",)), spec("moonshine-tiny", ())])
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=catalog).list(
        _env(), show_all=True)
    assert [m.capabilities for m in listing.models] == [("prompt", "word_timestamps"),
                                                       ("phonemes",), ()]


def test_a_models_size_is_its_largest_variant_not_their_sum(tmp_path):
    def asset(name, size):
        return PinnedAsset(f"https://example.invalid/{name}", size, "0" * 64, name)

    model = ModelSpec(id="whisper-medium", kind=Kind.STT, name="m", licence="MIT", variants=(
        ModelVariant("faster_whisper", (Mode.CPU,), assets=(asset("model.bin", 1_500_000_000),
                                                            asset("config.json", 2_000_000)),
                     fit={Mode.CPU: ModeFit(1)}),
        ModelVariant("mlx_whisper", (Mode.GPU,), assets=(asset("mlx/weights.npz",
                                                               1_400_000_000),),
                     fit={Mode.GPU: ModeFit(1)})))
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=ModelCatalog([model])).list(
        _env(), show_all=True)
    assert listing.models[0].size_mib == 1502


def test_each_mode_says_the_context_one_request_holds(tmp_path):
    gguf = PinnedAsset("https://example.invalid/m.gguf", 1, "0" * 64)
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,), assets=(gguf,),
                                             fit={Mode.CPU: ModeFit(1)}, ctx_size=8192),))
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=ModelCatalog([model])).list(
        _env(), show_all=True)
    assert listing.models[0].modes["cpu"].context_tokens == 8192


def test_each_text_mode_says_its_configured_window_slots_and_cache_type(tmp_path):
    gguf = PinnedAsset("https://example.invalid/m.gguf", 1, "0" * 64)
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,), assets=(gguf,),
                                             fit={Mode.CPU: ModeFit(1)}, ctx_size=8192),))
    service = _service(tmp_path, FakeEngineInstaller(), catalog=ModelCatalog([model]))
    state = service.list(_env(), show_all=True).models[0].modes["cpu"]
    assert (state.ctx_size, state.parallel, state.kv_cache_type) == (8192, 1, "f16")
    service.home.config_file.write_text(
        '[context."m"]\nctx_size = 32768\nparallel = 2\nkv_cache_type = "q8_0"\n',
        encoding="utf-8")
    state = service.list(_env(), show_all=True).models[0].modes["cpu"]
    assert (state.context_tokens, state.ctx_size, state.parallel, state.kv_cache_type) == (
        16384, 32768, 2, "q8_0")


def test_a_kind_with_no_context_says_none(tmp_path):
    whisper = ModelSpec(id="w", kind=Kind.STT, name="w", licence="MIT",
                        variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                               fit={Mode.CPU: ModeFit(1)}),))
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=ModelCatalog([whisper])).list(
        _env(), show_all=True)
    state = listing.models[0].modes["cpu"]
    assert (state.ctx_size, state.parallel, state.kv_cache_type) == (0, 0, "")


async def test_prepare_runs_ensure_engine_step_only_never_a_fetcher(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert installer.calls and installer.calls[0][0] == "llamacpp"


async def test_prepare_lists_the_model_prepared_in_that_mode(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert service.model("m", _env()).modes["cpu"].env == "prepared"


def _whisper(model_id, size_label):
    return ModelSpec(id=model_id, kind=Kind.STT, name=model_id, licence="MIT",
                     family="Whisper", size_label=size_label,
                     variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                            fit={Mode.CPU: ModeFit(1)}),))


_WHISPERS = ("whisper-small", "whisper-large-v3")


def _whisper_service(tmp_path):
    catalog = ModelCatalog([_whisper("whisper-small", "small"),
                            _whisper("whisper-large-v3", "large-v3")])
    return _service(tmp_path, FakeEngineInstaller(), catalog=catalog)


def _env_states(service):
    return {model_id: service.model(model_id, _env()).modes["cpu"].env for model_id in _WHISPERS}


async def test_preparing_one_whisper_size_prepares_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    assert set(_env_states(service).values()) == {"not_prepared"}

    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))

    assert _env_states(service) == {"whisper-small": "prepared",
                                    "whisper-large-v3": "prepared"}
    assert {m.id for m in service.list(_env(), prepared=True).models} == set(_WHISPERS)


async def test_removing_the_env_unprepares_every_size_and_stops_a_served_sibling(tmp_path):
    from omnia_infer.coordinator.replicas.pool import ReplicaPool

    service = _whisper_service(tmp_path)
    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    (service.home.engine_dir("faster_whisper") / "env").mkdir(parents=True)
    service.model_manager.register(ModelRef("whisper-small", Mode.CPU), "stt", ReplicaPool(
        "whisper-small", 0, launch_factory=lambda port, device, offload: None), "cpu",
        "faster_whisper")

    job = service.remove("whisper-large-v3", _env(), mode="cpu", part="env")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert set(_env_states(service).values()) == {"not_prepared"}
    assert not service.model_manager.registered(ModelRef("whisper-small", Mode.CPU))
    assert not service.home.engine_dir("faster_whisper").exists()


def test_a_lock_mismatch_offers_an_update_for_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    service.engine_installation.install_record.mark_installed(
        "faster_whisper", "cpu", "a-lock-an-older-version-installed", "0.7.4")

    assert set(_env_states(service).values()) == {"update_available"}


def test_an_adopted_operator_env_is_prepared_for_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    service.engine_installation.install_record.adopt("faster_whisper", ("cpu",), "0.7.5")

    assert set(_env_states(service).values()) == {"prepared"}


async def test_a_sibling_size_is_supported_once_another_is_prepared(tmp_path):
    service = _whisper_service(tmp_path)
    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    service.model_library.mark_weights(
        "whisper-large-v3", present=True, weights_mib=1,
        weights_dir=service.home.model_dir("stt", "whisper-large-v3"))

    small = service.model("whisper-small", _env()).modes["cpu"]
    large = service.model("whisper-large-v3", _env()).modes["cpu"]
    assert (small.supported, small.installed) == (True, False)
    assert (large.supported, large.installed, large.weights) == (True, True, "present")


@pytest.mark.parametrize("models_root", [None, "elsewhere/weights"])
async def test_fetch_runs_through_the_model_installer_every_container_actually_wires(
        tmp_path, models_root):
    """``EngineInstallation.model_installer`` is a required field, not an assert-guarded
    optional: a real fetch reaches the weights through it, end to end — into the home's own
    ``models/``, or the ``--models-dir`` one when one is set."""
    from omnia_infer.library.catalog.models import PinnedAsset

    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant(
                          "llamacpp", (Mode.CPU,),
                          assets=(PinnedAsset("http://x/w.gguf", 4, "deadbeef", "w.gguf"),),
                          fit={Mode.CPU: ModeFit(1)}),))
    fetched = []

    class FakeFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            fetched.append(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * asset.size)
            return dest

    installer = FakeEngineInstaller()
    model_installer = ModelInstaller(engine_installer=installer, fetch=FakeFetch())
    weights = tmp_path / models_root if models_root else None
    service = _service(tmp_path, installer, model_installer, models_root=weights)
    service.engine_installation.install_record.mark_installed("llamacpp", "cpu", "lock", "0.8.0")
    # Patch the catalog to carry this test's own pinned asset.
    lookup = service.catalog_lookup
    service.catalog_lookup = CatalogLookup(ModelCatalog([model]), lookup.model_offer,
                                           lookup.availability)
    job = service.fetch("m", "cpu", _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert [dest.name for dest in fetched] == ["w.gguf"]
    assert fetched[0].is_relative_to(weights or tmp_path / "models")
    assert service.model_library.entry("m").weights_present


def _registered(service, model_id, *modes):
    from omnia_infer.coordinator.replicas.pool import ReplicaPool

    for mode in modes:
        service.model_manager.register(ModelRef(model_id, mode), "stt", ReplicaPool(
            model_id, 0, launch_factory=lambda port, device, offload: None), "cpu",
            "faster_whisper")


def _any_registered(service, model_id):
    return any(service.model_manager.registered(ModelRef(model_id, m)) for m in Mode)


async def test_removing_the_weights_stops_every_mode_and_says_what_it_freed(tmp_path):
    service = _whisper_service(tmp_path)
    _registered(service, "whisper-small", Mode.CPU, Mode.GPU)
    folder = service.home.model_dir("stt", "whisper-small")
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"x" * 3_000_000)

    job = service.remove("whisper-small", _env(), part="weights")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert not _any_registered(service, "whisper-small")
    assert job.freed_mib == 3 and job.to_schema().freed_mib == 3
    assert not folder.exists()


async def test_removing_all_for_the_cpu_stops_a_model_running_on_the_gpu(tmp_path):
    """Its weights go, and they serve every mode: the GPU pool must not outlive them."""
    service = _whisper_service(tmp_path)
    _registered(service, "whisper-small", Mode.GPU)

    job = service.remove("whisper-small", _env(), mode="cpu", part="all")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert not _any_registered(service, "whisper-small")


def test_fetch_refuses_a_model_whose_env_is_not_prepared_before_any_download(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller())
    with pytest.raises(ModelNotPrepared) as refused:
        service.fetch("m", "cpu", _env())
    assert refused.value.status == 409
    assert service.job_board.list() == []


class TestWhatAListingSays:
    @staticmethod
    def _installed_small(tmp_path):
        service = _whisper_service(tmp_path)
        service.engine_installation.install_record.mark_installed(
            "faster_whisper", "cpu", "lock", "0.8.0")
        folder = service.home.model_dir("stt", "whisper-small")
        folder.mkdir(parents=True)
        (folder / "model.bin").write_bytes(b"x" * 2_000_000)
        service.model_library.mark_weights("whisper-small", present=True, weights_mib=2,
                                           weights_dir=folder)
        return service

    def test_an_admin_sees_every_model_and_may_manage(self, tmp_path):
        listing = self._installed_small(tmp_path).list(_env())
        assert listing.can_manage is True
        assert [m.id for m in listing.models] == list(_WHISPERS)
        small = next(m for m in listing.models if m.id == "whisper-small")
        assert small.installed_mib == 2

    def test_a_use_only_token_sees_installed_and_supported_modes_only(self, tmp_path):
        listing = self._installed_small(tmp_path).list(_env(), admin=False)
        assert listing.can_manage is False
        [model] = listing.models
        assert model.id == "whisper-small" and set(model.modes) == {"cpu"}
        assert model.modes["cpu"].installed and model.modes["cpu"].supported

    async def test_a_loaded_mode_says_where_it_runs(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        service = self._installed_small(tmp_path)
        ref = ModelRef("whisper-small", Mode.CPU)
        service.installed_models.ensure(ref)
        await to_model(service.model_manager, ref, "POST", "/x", b"{}", {})
        cpu = service.model("whisper-small", _env()).modes["cpu"]
        assert (cpu.loaded, cpu.device, cpu.offload) == (True, "cpu:0", 0.0)


def test_weights_fetched_under_another_models_dir_are_absent_here(tmp_path):
    service = _whisper_service(tmp_path)
    service.model_library.mark_weights(
        "whisper-small", present=True, weights_mib=480,
        weights_dir=tmp_path / "old-weights" / "stt" / "whisper-small")

    assert service.model("whisper-small", _env()).modes["cpu"].weights == "absent"

    service.model_library.mark_weights(
        "whisper-small", present=True, weights_mib=480,
        weights_dir=service.home.model_dir("stt", "whisper-small"))
    assert service.model("whisper-small", _env()).modes["cpu"].weights == "present"


# --- 1.1: speed and calibration (D40) -------------------------------------------------------------

def _costed_catalog():
    gguf = PinnedAsset("https://example.invalid/m.gguf", 2_000_000_000, "0" * 64, "m.gguf")
    return ModelCatalog([ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                                   variants=(ModelVariant(
                                       "llamacpp", (Mode.CPU,), assets=(gguf,),
                                       fit={Mode.CPU: ModeFit(2500)},
                                       cost=ModelCost(kv_bytes_per_token=0,
                                                      active_params_b=1.0)),))])


def _calibration(tmp_path):
    book = CalibrationBook(tmp_path / "calibration.json")

    async def forward(*_request):
        raise AssertionError("nothing is measured here")

    return SpeedCalibration(book, SpeedEstimator(calibrated=book.efficiency), forward)


def _submitted(service):
    """Every job's steps, as submitted."""
    seen = []
    submit = service.job_board.submit

    def spy(kind, target, steps):
        seen.append((kind, list(steps)))
        return submit(kind, target, steps)

    service.job_board.submit = spy
    return seen


def test_a_text_mode_says_its_speed_here(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog(),
                       calibration=_calibration(tmp_path))
    speed = service.model("m", _env()).modes["cpu"].speed
    # 0.55 x 40 GB/s (the conservative CPU prior) / 2 GB a token.
    assert speed == SpeedInfo(11.0, 0, "estimated")
    service.calibration.book.record("llamacpp", "cpu", "cpu", measured_tps=10.0,
                                    estimated_tps=20.0, model_id="m")
    assert service.model("m", _env()).modes["cpu"].speed == SpeedInfo(10.0, 0, "measured")


def test_without_an_estimator_no_speed_is_listed(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog())
    assert service.model("m", _env()).modes["cpu"].speed is None


async def test_a_prepare_ends_by_calibrating_and_a_fetch_only_when_unmeasured(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog(),
                       calibration=_calibration(tmp_path))
    seen = _submitted(service)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"  # nothing installed: the calibration is skipped, not failed
    kind, steps = seen[0]
    assert kind == "prepare" and isinstance(steps[-1], CalibrateStep)
    assert steps[-1].refresh and steps[-1].outcome == "skipped"
    service.fetch("m", "cpu", _env())
    kind, steps = seen[1]
    assert [type(step) for step in steps] == [FetchWeightsStep, CalibrateStep]
    assert not steps[1].refresh


async def test_without_a_calibration_a_prepare_measures_nothing(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog())
    seen = _submitted(service)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert not any(isinstance(step, CalibrateStep) for step in seen[0][1])


def test_calibrate_refuses_a_model_not_ready_to_load(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog(),
                       calibration=_calibration(tmp_path))
    with pytest.raises(ModelNotInstalled):
        service.calibrate("m", "cpu", _env())
    bare = _service(tmp_path / "bare", FakeEngineInstaller(), catalog=_costed_catalog())
    with pytest.raises(ModelNotInstalled):
        bare.calibrate("m", "cpu", _env())


async def test_calibrate_loads_the_named_model(tmp_path):
    service = _service(tmp_path, FakeEngineInstaller(), catalog=_costed_catalog(),
                       calibration=_calibration(tmp_path))
    from omnia_infer.coordinator.models.installed import ModeInstall

    service.installed_models.state = lambda spec, mode, env=None: ModeInstall(
        True, spec.variants[0], "prepared", 0, True)
    seen = _submitted(service)
    job = service.calibrate("m", "cpu", _env())
    assert job.kind == "calibrate"
    step = seen[0][1][0]
    assert isinstance(step, CalibrateStep) and step.model_id == "m" and step.refresh
